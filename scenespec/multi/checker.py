"""The staged checker for spec v1: one model output in, every stage reported separately, as the v0 checker does."""
from scenespec.multi.geometry import check_geometry
from scenespec.multi.spec import parse_spec
from scenespec.spec import SpecError


def check_output(text, contract, sizes, sim=None, controller=None):
    """{"stage1", "stage2", "stage3", "stage4", "passed", "reason", "checks"}. `passed` is the verdict of stages 1 to 3;
    stage 4 (`controller`) is reported on its own and never changes it. A stage that did not run is None."""
    report = {"stage1": False, "stage2": None, "stage3": None, "stage4": None, "passed": False, "reason": "", "checks": {}}
    try:
        spec = parse_spec(text)
    except SpecError as error:
        report["reason"], report["detail"] = f"stage1:{error.reason}", str(error)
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
    elif controller is not None:
        checks4, measured4 = controller(spec, contract.relation)
        report["stage4"] = all(checks4.values())
        report["stage4_checks"], report["stage4_measured"] = checks4, measured4
    return report
