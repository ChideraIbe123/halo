"""The staged checker: one model output in, every stage reported separately. Stage 3 runs only when a Menagerie
path is given, so stages 1 and 2 import nothing beyond the standard library.

A stage that an earlier failure made impossible is reported as not run (None), never as passed.
"""
from scenespec.geometry import check_geometry
from scenespec.spec import SpecError, parse_spec


def check_output(text, contract, sizes, sim=None):
    """{"stage1": bool, "stage2": bool | None, "stage3": bool | None, "passed": bool, ...details}.
    `sim` is a callable (spec, relation) -> (checks, measurements) for stage 3, or None to stop after stage 2.
    Stage 2 passes only when every check is True: a check with no size reference (None) fails the stage."""
    report = {"stage1": False, "stage2": None, "stage3": None, "passed": False, "reason": "", "checks": {}}
    try:
        spec = parse_spec(text)
    except SpecError as error:
        report["reason"] = f"stage1:{error.reason}"
        report["detail"] = str(error)
        return report
    report["stage1"] = True
    geometry = check_geometry(spec, contract, sizes)
    report["checks"].update(geometry)
    report["stage2"] = all(v is True for v in geometry.values())
    if not report["stage2"]:
        report["reason"] = "stage2:" + ",".join(k if v is False else f"{k}=no_reference" for k, v in geometry.items() if v is not True)
        return report
    if sim is None:
        report["passed"] = True
        return report
    checks, measured = sim(spec, contract.relation)
    report["checks"].update(checks)
    report["measured"] = measured
    report["stage3"] = all(checks.values())
    report["passed"] = report["stage3"]
    if not report["stage3"]:
        report["reason"] = "stage3:" + ",".join(k for k, v in checks.items() if not v)
    return report
