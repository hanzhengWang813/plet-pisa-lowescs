"""Indicator blocks used for block-wise attribution and grouped reporting.

The eight blocks are those reported in the paper; ``s_FEMALE``, ``s_REPEAT``
and the within-school mean indicators are assigned to the block of their
student-level counterpart.
"""
GROUPS = {
    "family_socioeconomic": [
        "s_ESCS", "s_HOMEPOS", "s_CULTPOSS", "s_HEDRES", "s_ICTRES", "s_WEALTH",
        "s_HISEI", "s_SISCO", "s_HISCED", "s_PAREDINT", "s_HOMESCH", "s_EXPECEDU"],
    "digital_ict": [
        "s_INTICT", "s_ICTHOME", "s_ICTSCH", "s_ICTQUAL", "s_ICTFEED", "s_ICTOUT",
        "s_ICTWKDY", "s_ICTREG", "s_ICTEFFIC", "s_ENTUSE", "s_USESCH", "s_COGACT",
        "c_DIGPREP", "c_AVLRSOFT"],
    "science_affect_epistemology": [
        "s_SCIEEFF", "s_EPIST", "s_ENVAWARE", "s_JOYSCIE", "s_INSTSCIE", "s_BSMJ",
        "s_ENGSCIPR", "s_COGABIL"],
    "self_regulation_motivation": [
        "s_SELFREG", "s_GOALSET", "s_PERSEV", "s_WORKMAST", "s_MASTGOAL",
        "s_GFOFAIL", "s_RESILIENCE", "s_ADAPTIVITY", "s_PERFEED", "s_GROSAGR"],
    "belonging_psychological_safety": [
        "s_BELONG", "s_RELATST", "s_FEELSAFE", "s_BULLIED", "s_DISCLIM"],
    "teacher_support_instruction": [
        "s_TEACHSUP", "s_IBTEACH", "s_DIRINS", "c_EDULEAD", "c_INSTLEAD",
        "c_SCHAUTO", "c_TCHPART", "c_ENROURG", "c_ENCOURPG", "c_NEGSCLIM",
        "c_STDTEST", "c_TDTEST", "c_ALLACTIV", "c_PROATCE", "c_TOTAT",
        "c_CREACTIV", "c_STUBEHA", "c_TEACHBEHA", "c_SCHSEL"],
    "school_structure_resources": [
        "c_SCHSIZE", "c_CLSIZE", "c_RATCMP1", "c_RATCMP2", "c_STRATIO",
        "c_SCHLTYPE", "c_PRIVATESCH", "c_EDUSHORT", "c_STAFFSHORT"],
    "demographics_trajectory": [
        "s_FEMALE", "s_AGE", "s_GRADE", "s_IMMIG", "s_REPEAT"],
}
# within-school mean indicators ("sm_<name>") belong to their source block
for _g, _cols in list(GROUPS.items()):
    GROUPS[_g] = _cols + ["sm_" + c for c in _cols]


def group_of(name):
    if name == "sm_logn":                 # within-school mean of log(school size)
        return "school_structure_resources"
    base = name[3:] if name.startswith("sm_") else name
    for g, cols in GROUPS.items():
        if base in cols or name in cols:
            return g
    return "unassigned"


def group_shares(names, values):
    """Sum of ``values`` (e.g. mean|phi|) per block, as percentages."""
    tot = float(sum(values)) or 1.0
    out = {}
    for g in GROUPS:
        out[g] = 100.0 * sum(v for n, v in zip(names, values) if group_of(n) == g) / tot
    return out
