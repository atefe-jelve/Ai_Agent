
from collections import defaultdict

import pytest


# Store results for this pytest session
evaluation_results = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):

    outcome = yield
    report = outcome.get_result()

    # Only track test execution results
    if report.when != "call":
        return

    # Only track our Golden Dataset tests
    if not hasattr(item, "callspec"):
        return

    test_data = item.callspec.params.get(
        "test_case_data"
    )

    if test_data is None:
        return

    category = test_data["category"]

    evaluation_results[item.nodeid] = {
        "id": test_data["id"],
        "category": category,
        "passed": report.passed,
        "failed": report.failed,
        "skipped": report.skipped,
    }


def pytest_terminal_summary(
    terminalreporter,
    exitstatus,
    config,
):

    if not evaluation_results:
        return

    terminalreporter.write_sep(
        "=",
        "AI AGENT EVALUATION REPORT",
    )

    groups = defaultdict(list)

    for result in evaluation_results.values():
        groups[result["category"]].append(result)

    total_passed = 0
    total_evaluated = 0

    for category in [
        "positive",
        "negative",
        "hard_negative",
    ]:

        results = groups.get(category, [])

        passed = sum(
            result["passed"]
            for result in results
        )

        failed = sum(
            result["failed"]
            for result in results
        )

        skipped = sum(
            result["skipped"]
            for result in results
        )

        evaluated = passed + failed

        total_passed += passed
        total_evaluated += evaluated

        if evaluated:
            accuracy = passed / evaluated * 100
            score = f"{accuracy:.1f}%"
        else:
            score = "N/A"

        terminalreporter.write_line(
            f"{category.upper()}: "
            f"PASS={passed}, FAIL={failed}, "
            f"SKIP={skipped}, "
            f"Accuracy={score}"
        )

    if total_evaluated:
        overall = total_passed / total_evaluated * 100
        overall_score = f"{overall:.1f}%"
    else:
        overall_score = "N/A"

    terminalreporter.write_sep("-", "OVERALL")

    terminalreporter.write_line(
        f"Passed: {total_passed}/{total_evaluated}"
    )

    terminalreporter.write_line(
        f"Accuracy: {overall_score}"
    )
