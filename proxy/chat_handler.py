from storage.trajectory_store import TrajectoryStore
from agent_memory.app.search_cache import SearchMemoryCache, memory_types_from_config
from judge.direct_response_judge import (
    DIRECT_JUDGE_SYSTEM_PROMPT,
    build_direct_judge_prompt,
    parse_direct_judge_output,
)
from judge.prm_scorer import PRMScorer
from policy.generate_with_logprobs import clean_text, generate_with_logprobs
from policy.model_manager import MODEL_NAME
from proxy.turn_type import is_training_turn, normalize_turn_type
from runtime_config import load_config, resolve_project_path
from retrieval.context_builder import build_search_context
from retrieval.need_search import decide_need_search, strip_search_prefix
from retrieval.web_search_client import WebSearchClient
from skill_runtime.skill_evolver import DEFAULT_CATEGORIES, SkillEvolver
from skill_runtime.skill_manager import SkillManager
from skill_runtime.skill_selector import SkillSelector
from trainer.data_formatter import sample_exclusion

class ChatHandler:
    def __init__(self,model_manager,judge_client,prm_scorer=None):
        self.store = TrajectoryStore()
        self.model_manager = model_manager
        self.judge_client = judge_client
        self.prm_scorer = prm_scorer or PRMScorer(judge_client)
        config = load_config()
        self.chat_config = config["chat"]
        self.judge_config = config["judge"]
        self.retrieval_config = config.get("retrieval",{})
        self.memory_config = config.get("memory",{})
        self.skills_config = config.get("skills",{})
        self.search_memory_cache = SearchMemoryCache(
            db_path=resolve_project_path(
                self.memory_config.get("db_path","agent_memory/data/memory.db")
            )
        )
        self.skill_manager = SkillManager(
            skills_dir=resolve_project_path(self.skills_config.get("dir","skills")),
            enabled=bool(self.skills_config.get("enabled",True)),
        )
        self.skill_evolver = SkillEvolver(
            skill_manager=self.skill_manager,
            llm_client=judge_client,
        )
        self.skill_selector = SkillSelector(self.skill_manager)

    def available_modes(self) -> dict:
        modes = self.chat_config.get("modes",{})
        return modes if isinstance(modes,dict) else {}

    def resolve_mode_config(self,mode: str | None = None) -> dict:
        mode_name = mode or self.chat_config.get("default_mode","default")
        merged = dict(self.chat_config)
        modes = self.available_modes()
        mode_config = modes.get(mode_name,{})
        if isinstance(mode_config,dict):
            merged.update(mode_config)
        merged["mode"] = mode_name
        return merged

    def resolve_runtime_config(
            self,
            mode: str | None = None,
            overrides: dict | None = None,
    ) -> dict:
        mode_config = self.resolve_mode_config(mode)
        if overrides:
            mode_config.update(overrides)
        return mode_config

    def handle_user_message(
            self,
            conversation_id: str,
            user_message: str,
            mode: str | None = None,
            runtime_overrides: dict | None = None,
            turn_type: str = "main",
    ) -> str:
        turn_type = normalize_turn_type(turn_type)
        collect_training_data = is_training_turn(turn_type)
        effective_user_message,_ = strip_search_prefix(
            user_message,
            self.retrieval_config,
        )
        effective_user_message = effective_user_message or user_message

        if collect_training_data:
            # 1. 当前 main 用户消息先作为上一轮 assistant 回复的 next_state
            self.close_previous_pending_turn(
                conversation_id=conversation_id,
                next_user_message=effective_user_message
            )
        else:
            print(
                f"[OpenClaw] SIDE session={conversation_id} → skipped "
                "(no training data)",
                flush=True,
            )

        # 2. 生成当前轮 assistant 回复
        model,tokenizers,adapter_version = self.model_manager.get()

        mode_config = self.resolve_runtime_config(mode,runtime_overrides)
        active_skills = []
        active_skills_text = ""
        if collect_training_data and bool(self.skills_config.get("enabled",True)):
            active_skills = self.select_active_skills(
                model=model,
                tokenizer=tokenizers,
                task_desc=effective_user_message,
            )
            active_skills_text = self.skill_manager.format_for_conversation(active_skills)
        search_metadata = self.resolve_search_metadata(
            conversation_id=conversation_id,
            user_message=user_message,
            effective_user_message=effective_user_message,
            turn_type=turn_type,
            model=model,
            tokenizer=tokenizers,
        )
        history_turns = self.store.load_recent_turns(
            conversation_id=conversation_id,
            limit=int(mode_config.get("context_turns",0)),
            include_pending=True,
        )
        prompt_next = self.build_prompt(
            tokenizer=tokenizers,
            user_message=effective_user_message,
            mode_config=mode_config,
            history_turns=history_turns,
            search_context=search_metadata.get("search_context") or None,
            active_skills_text=active_skills_text or None,
        )

        result = generate_with_logprobs(
            model=model,
            tokenizer=tokenizers,
            prompt_text=prompt_next,
            max_new_tokens=int(mode_config.get("max_new_tokens",200)),
            temperature=float(mode_config.get("temperature",0.3)),
            repeat_ngram_size=int(mode_config.get("repeat_ngram_size",0)),
            max_repeated_ngram_count=int(
                mode_config.get("max_repeated_ngram_count",0)
            ),
            min_tokens_before_repeat_check=int(
                mode_config.get("min_tokens_before_repeat_check",0)
            ),
        )

        assistant_response = result["response"]

        if collect_training_data:
            # 3. 当前 main assistant 回复存成 pending，等待下一轮 main next_state
            self.store.create_pending_turn(
                conversation_id=conversation_id,
                user_message=effective_user_message,
                prompt_text=prompt_next,
                assistant_response=assistant_response,
                prompt_token_ids=result["prompt_token_ids"],
                completion_token_ids=result["completion_token_ids"],
                old_token_logprobs=result["old_token_logprobs"],
                adapter_version=adapter_version,
                model_name=MODEL_NAME,
                turn_type=turn_type,
                search_query=search_metadata.get("search_query"),
                search_context=search_metadata.get("search_context"),
                search_results=search_metadata.get("search_results") or [],
                search_used=bool(search_metadata.get("search_used",False)),
                search_error=search_metadata.get("search_error"),
                search_decision_reason=search_metadata.get(
                    "search_decision_reason"
                ),
                skill_generation=self.skill_manager.generation,
                active_skill_names=[skill.name for skill in active_skills],
            )

        return assistant_response

    def select_active_skills(self,model,tokenizer,task_desc: str):
        top_k = int(self.skills_config.get("skill_top_k",3))
        selection_mode = str(self.skills_config.get("selection_mode","model")).lower()
        if selection_mode == "none":
            return []
        if selection_mode != "model":
            return self.skill_manager.retrieve(task_desc,top_k=top_k)

        try:
            return self.skill_selector.select(
                model=model,
                tokenizer=tokenizer,
                task_desc=task_desc,
                top_k=top_k,
                max_new_tokens=int(
                    self.skills_config.get("selection_max_new_tokens",96)
                ),
                temperature=float(
                    self.skills_config.get("selection_temperature",0.0)
                ),
            )
        except Exception as exc:
            print(f"[OpenClaw] skill selection failed: {exc}",flush=True)
            return []


    def resolve_search_metadata(
            self,
            conversation_id: str,
            user_message: str,
            effective_user_message: str,
            turn_type: str,
            model,
            tokenizer,
    ) -> dict:
        metadata = {
            "search_used": False,
            "search_query": None,
            "search_context": None,
            "search_results": [],
            "search_error": None,
            "search_decision_reason": None,
            "memory_used": False,
            "memory_support": None,
            "memory_result_ids": [],
            "memory_cache_write_id": None,
        }

        decision = decide_need_search(
            user_message=user_message,
            turn_type=turn_type,
            retrieval_config=self.retrieval_config,
            model=model,
            tokenizer=tokenizer,
        )
        metadata["search_decision_reason"] = decision.reason

        if not decision.should_search:
            return metadata

        query = decision.query or effective_user_message
        metadata["search_query"] = query

        memory_supported = False
        if self.memory_first_enabled(decision):
            memory_supported = self.resolve_memory_first_context(
                metadata=metadata,
                query=query,
                conversation_id=conversation_id,
            )
        if memory_supported:
            return metadata

        client = WebSearchClient(
            provider=str(self.retrieval_config.get("search_provider","duckduckgo")),
            timeout_seconds=float(self.retrieval_config.get("timeout_seconds",10)),
        )
        response = client.search(
            query=query,
            max_results=int(self.retrieval_config.get("max_results",5)),
        )
        metadata["search_results"] = response.results_as_dicts()
        if response.error:
            metadata["search_error"] = response.error
            print(
                f"[OpenClaw] search failed session={conversation_id} "
                f"reason={response.error}",
                flush=True,
            )
            return metadata

        self.cache_search_results_as_memory(
            metadata=metadata,
            query=query,
            conversation_id=conversation_id,
        )

        search_context = build_search_context(
            query=query,
            results=response.results,
            max_snippet_chars=int(
                self.retrieval_config.get("max_snippet_chars",1200)
            ),
            max_context_chars=int(
                self.retrieval_config.get("max_context_chars",4000)
            ),
        )
        if not search_context:
            metadata["search_error"] = "empty search context"
            return metadata

        metadata["search_context"] = search_context
        metadata["search_used"] = True
        print(
            f"[OpenClaw] search used session={conversation_id} "
            f"query={query!r} results={len(response.results)}",
            flush=True,
        )
        return metadata

    def memory_first_enabled(self,decision) -> bool:
        if not bool(self.memory_config.get("enabled",False)):
            return False
        if not bool(self.memory_config.get("memory_first_enabled",True)):
            return False
        if getattr(decision,"disabled",False):
            return False
        if getattr(decision,"forced",False) and not bool(
            self.memory_config.get("memory_first_forced_search",False)
        ):
            return False
        return True

    def resolve_memory_first_context(
            self,
            metadata: dict,
            query: str,
            conversation_id: str,
    ) -> bool:
        try:
            supported,context,results,support = self.search_memory_cache.lookup(
                query=query,
                project_id=self.memory_project_id(),
                session_id=conversation_id,
                top_k=int(self.memory_config.get("memory_top_k",5)),
                memory_types=memory_types_from_config(
                    self.memory_config.get("memory_first_types")
                ),
                min_score=float(self.memory_config.get("memory_min_score",6.0)),
                min_confidence=float(
                    self.memory_config.get("memory_min_confidence",0.6)
                ),
                min_keyword_coverage=float(
                    self.memory_config.get("memory_min_keyword_coverage",0.35)
                ),
            )
        except Exception as exc:
            metadata["memory_support"] = {
                "supported": False,
                "reason": f"memory lookup failed: {exc}",
            }
            print(
                f"[OpenClaw] memory lookup failed session={conversation_id} reason={exc}",
                flush=True,
            )
            return False

        metadata["memory_support"] = support
        metadata["memory_result_ids"] = [result.memory.id for result in results]
        if not supported:
            print(
                f"[OpenClaw] memory insufficient session={conversation_id} "
                f"reason={support.get('reason')} query={query!r}",
                flush=True,
            )
            return False

        metadata["search_context"] = context
        metadata["search_used"] = False
        metadata["memory_used"] = True
        print(
            f"[OpenClaw] memory used session={conversation_id} "
            f"query={query!r} results={len(results)}",
            flush=True,
        )
        return True

    def cache_search_results_as_memory(
            self,
            metadata: dict,
            query: str,
            conversation_id: str,
    ):
        if not bool(self.memory_config.get("enabled",False)):
            return
        if not bool(self.memory_config.get("cache_search_results",True)):
            return
        if not metadata.get("search_results"):
            return
        try:
            memory = self.search_memory_cache.save_search_results(
                query=query,
                results=metadata.get("search_results") or [],
                project_id=self.memory_project_id(),
                session_id=conversation_id,
                ttl_days=int(self.memory_config.get("search_cache_ttl_days",30)),
                confidence=float(
                    self.memory_config.get("search_cache_confidence",0.72)
                ),
                importance=float(
                    self.memory_config.get("search_cache_importance",0.55)
                ),
                max_results=int(self.memory_config.get("search_cache_max_results",5)),
            )
        except Exception as exc:
            print(
                f"[OpenClaw] search memory cache failed session={conversation_id} "
                f"reason={exc}",
                flush=True,
            )
            return

        if memory is None:
            return
        metadata["memory_cache_write_id"] = memory.id
        print(
            f"[OpenClaw] search cached to memory session={conversation_id} "
            f"memory_id={memory.id}",
            flush=True,
        )

    def memory_project_id(self) -> str | None:
        value = self.memory_config.get("project_id")
        return str(value) if value else None


    def close_previous_pending_turn(
            self,
            conversation_id: str,
            next_user_message: str
    ):
        pending = self.store.get_latest_pending_turn(conversation_id)

        if not pending:
            return

        judged = self.prm_scorer.score_next_state(
            prev_user_message=pending["user_message"],
            assistant_response=pending["assistant_response"],
            next_user_message=next_user_message,
        )

        if judged.get("all_votes_failed"):
            print("\n上一轮 next_state 评价失败，pending 保留，不写训练样本：")
            print(judged)
            return

        self.store.update_turn_with_next_state(
            turn_id=pending["id"],
            next_user_message=next_user_message,
            label=judged["label"],
            reward=judged["reward"],
            reason=judged["reason"],
            confidence=judged["confidence"],
        )

        self.maybe_evolve_skills(
            pending=pending,
            judged=judged,
            next_user_message=next_user_message,
        )


        excluded,_ = sample_exclusion(
            has_next_state=True,
            reward=judged.get("reward",0.0),
            confidence=judged.get("confidence"),
            min_confidence=float(self.judge_config.get("min_confidence",0.5)),
        )
        loss_mask_value = 0 if excluded else 1
        if bool(self.judge_config.get("debug_logs",False)):
            print("\n上一轮已完成 next_state 评价：")
            print(judged)
        else:
            print(
                "[OpenClaw] previous judged "
                f"label={judged.get('label')} "
                f"reward={judged.get('reward')} "
                f"confidence={judged.get('confidence')} "
                f"loss_mask={loss_mask_value}",
                flush=True,
            )


    def score_and_close_remaining_pending(self,conversation_id: str) -> bool:
        pending = self.store.get_latest_pending_turn(conversation_id)
        if not pending:
            return False

        judged = self.score_direct_response(
            question=pending["user_message"],
            answer=pending["assistant_response"],
        )

        reward = float(judged.get("reward",0.0) or 0.0)
        label = self.direct_reward_label(reward)
        self.store.update_turn_with_direct_judge(
            turn_id=pending["id"],
            label=label,
            reward=reward,
            reason=judged.get("reason",""),
            confidence=float(judged.get("confidence",0.0) or 0.0),
        )

        if bool(self.judge_config.get("debug_logs",False)):
            print("\n剩余 pending 已完成 direct 评价：")
            print(judged)
        else:
            print(
                "[OpenClaw] remaining pending direct-judged "
                f"label={label} "
                f"reward={reward} "
                f"confidence={judged.get('confidence')}",
                flush=True,
            )
        return True

    def score_direct_response(self,question: str,answer: str) -> dict:
        votes = int(self.judge_config.get("votes",3))
        temperature = float(self.judge_config.get("temperature",0.2))
        user_prompt = build_direct_judge_prompt(question=question,answer=answer)

        vote_results = []
        for vote_index in range(1,votes + 1):
            try:
                raw = self.judge_client.chat(
                    system_prompt=DIRECT_JUDGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )
                parsed = parse_direct_judge_output(raw)
            except Exception as exc:
                parsed = {
                    "reward": 0,
                    "confidence": 0.0,
                    "reason": f"vote {vote_index} direct judge 调用失败：{exc}",
                    "judge_error": True,
                }
            else:
                parsed["judge_error"] = False

            parsed["vote_index"] = vote_index
            vote_results.append(parsed)

        rewards = [int(vote["reward"]) for vote in vote_results]
        counts = {reward: rewards.count(reward) for reward in [-1,0,1]}
        final_reward = max(counts.items(),key=lambda item: item[1])[0]
        if counts[final_reward] <= len(rewards) / 2:
            avg_reward = sum(rewards) / len(rewards)
            if avg_reward > 0:
                final_reward = 1
            elif avg_reward < 0:
                final_reward = -1
            else:
                final_reward = 0

        agreement = sum(1 for reward in rewards if reward == final_reward) / len(rewards)
        confidence = (
            sum(float(vote.get("confidence",0.0)) for vote in vote_results)
            / len(vote_results)
            * agreement
        )
        reasons = [
            f"vote{vote['vote_index']}={vote['reward']}: {vote['reason']}"
            for vote in vote_results
        ]
        return {
            "reward": final_reward,
            "confidence": round(confidence,4),
            "reason": (
                f"direct judge 多票评分 rewards={rewards}, final={final_reward}. "
                + " | ".join(reasons)
            ),
            "votes": vote_results,
            "judge_error_count": sum(
                1 for vote in vote_results if vote.get("judge_error",False)
            ),
        }

    def direct_reward_label(self,reward: float) -> str:
        if reward > 0:
            return "direct_positive"
        if reward < 0:
            return "direct_negative"
        return "direct_neutral"


    def maybe_evolve_skills(
            self,
            pending: dict,
            judged: dict,
            next_user_message: str,
    ):
        if not bool(self.skills_config.get("enabled",True)):
            return
        if not bool(self.skills_config.get("evolve_enabled",False)):
            return

        reward = float(judged.get("reward",0.0) or 0.0)
        threshold = float(self.skills_config.get("evolve_min_failure_reward",0))
        if reward > threshold:
            return

        failure_sample = {
            "prompt_text": pending.get("prompt_text") or pending.get("user_message"),
            "response_text": pending.get("assistant_response"),
            "reward": reward,
            "judge_reason": judged.get("reason"),
            "next_user_message": next_user_message,
            "active_skill_names": pending.get("active_skill_names"),
        }

        before_generation = self.skill_manager.generation
        try:
            added = self.skill_evolver.evolve_from_samples(
                [failure_sample],
                categories=self.skills_config.get("categories") or DEFAULT_CATEGORIES,
                max_new_skills=int(self.skills_config.get("max_new_skills",3)),
            )
        except Exception as exc:
            print(f"[OpenClaw] skill evolution failed: {exc}",flush=True)
            return

        if not added:
            return

        self.store.mark_turn_skill_evolved(int(pending["id"]))
        stale_count = self.store.mark_stale_pending_before_generation(
            self.skill_manager.generation
        )
        cleared_queue_files = self.clear_skill_evolution_queue_files()
        print(
            "[OpenClaw] skill evolved "
            f"generation={before_generation}->{self.skill_manager.generation} "
            f"added={[skill.name for skill in added]} "
            f"stale_pending={stale_count} "
            f"cleared_queue_files={cleared_queue_files}",
            flush=True,
        )

    def clear_skill_evolution_queue_files(self) -> list[str]:
        if not bool(self.skills_config.get("clear_queue_on_evolve",True)):
            return []

        queue_files = self.skills_config.get("queue_files") or [
            "data_rl/conversation_samples.jsonl",
            "data_rl/grpo_groups.jsonl",
            "data_rl/grpo_samples.jsonl",
            "data_rl/grpo_samples_with_ref.jsonl",
        ]
        cleared = []
        for file_name in queue_files:
            path = resolve_project_path(file_name)
            if not path.exists() or not path.is_file():
                continue
            try:
                path.unlink()
                cleared.append(str(path))
            except OSError as exc:
                print(
                    f"[OpenClaw] clear skill queue failed path={path} reason={exc}",
                    flush=True,
                )
        return cleared


    def build_prompt(
            self,
            tokenizer,
            user_message: str,
            mode_config: dict,
            history_turns: list[dict] | None = None,
            search_context: str | None = None,
            active_skills_text: str | None = None,
    ) -> str:
        messages = [
            {
                "role": "system",
                "content": mode_config.get(
                    "system_prompt",
                    "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。",
                )
            },
        ]

        if search_context:
            messages.append({
                "role": "system",
                "content": clean_text(search_context),
            })

        if active_skills_text:
            messages.append({
                "role": "system",
                "content": clean_text(active_skills_text),
            })

        for turn in history_turns or []:
            if turn.get("user_message"):
                messages.append({
                    "role": "user",
                    "content": clean_text(turn["user_message"]),
                })
            if turn.get("assistant_response"):
                messages.append({
                    "role": "assistant",
                    "content": clean_text(turn["assistant_response"]),
                })

        messages.append({
            "role": "user",
            "content": user_message,
        })


        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        if isinstance(prompt,str):
            return clean_text(prompt)

        if isinstance(prompt,(list,tuple)) and all(isinstance(token,int) for token in prompt):
            return clean_text(tokenizer.decode(list(prompt)))

        return clean_text(str(prompt))
