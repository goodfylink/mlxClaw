TRAINING_TURN_TYPE = "main"
DEFAULT_TURN_TYPE = "main"


def _header_value(headers,header_name: str):
    if not headers:
        return None

    target = header_name.lower()
    for key,value in dict(headers).items():
        if str(key).lower() == target:
            return value

    return None


def normalize_turn_type(value,default: str = DEFAULT_TURN_TYPE) -> str:
    default_text = str(default or DEFAULT_TURN_TYPE).strip().lower()
    default_text = default_text or DEFAULT_TURN_TYPE

    if value is None:
        return default_text

    text = str(value).strip().lower()
    return text or default_text


def resolve_turn_type(headers=None,body=None,default: str = DEFAULT_TURN_TYPE) -> str:
    header_turn_type = _header_value(headers,"X-Turn-Type")
    if header_turn_type is not None:
        return normalize_turn_type(header_turn_type,default=default)

    if isinstance(body,dict) and body.get("turn_type") is not None:
        return normalize_turn_type(body.get("turn_type"),default=default)

    return normalize_turn_type(default,default=default)


def is_training_turn(turn_type: str) -> bool:
    return normalize_turn_type(turn_type) == TRAINING_TURN_TYPE
