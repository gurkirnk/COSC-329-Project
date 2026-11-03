"""README generated sections."""
def test_readme_tables_are_in_sync():
    """The CPT/scenario tables in README.md are generated; keep them current."""
    from planner.report import main as report_main

    assert report_main(["--check"]) == 0, "run: python -m planner.report"
