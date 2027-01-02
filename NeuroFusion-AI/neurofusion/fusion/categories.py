"""The four detection categories. Category = what is happening; risk level = how serious."""
NORMAL = "Normal Activity"
SUSPICIOUS = "Suspicious / Aggressive Behaviour"
VIOLENCE = "Physical Violence"
CROWD = "Crowd-Related Risk"
NOT_ASSESSED = "Not assessed"
COLOURS = {NORMAL: "green", SUSPICIOUS: "yellow", VIOLENCE: "red", CROWD: "orange", NOT_ASSESSED: "gray"}


def categorise(has_video, model_violence, rule_altercation, crowd_abnormal):
    """Only the trained video model may report violence; motion rules report suspicion."""
    if not has_video:
        return NOT_ASSESSED
    if model_violence:
        return VIOLENCE
    if rule_altercation:
        return SUSPICIOUS
    return CROWD if crowd_abnormal else NORMAL
