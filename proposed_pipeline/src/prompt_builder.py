def build_prompt(profile: dict, frame: dict, global_style: str = "", global_negative: str = ""):
    trigger = profile.get("trigger_token", "")
    identity = profile.get("identity_prompt", "")
    outfit = profile.get("outfit_prompt", "")
    style = profile.get("style_prompt", global_style)

    action = frame.get("text", "")
    objects = frame.get("scene_objects", "")
    expression = frame.get("expression", "")

    prompt_parts = [
        trigger,
        identity,
        outfit,
        action,
        objects,
        expression,
        style,
    ]

    negative_parts = [
        profile.get("negative_prompt", ""),
        global_negative,
        "bad hands",
        "bad eyes",
        "extra eyes",
        "deformed face",
        "inconsistent clothing",
        "different outfit",
    ]

    prompt = ", ".join([p for p in prompt_parts if p])
    negative_prompt = ", ".join([p for p in negative_parts if p])

    return prompt, negative_prompt