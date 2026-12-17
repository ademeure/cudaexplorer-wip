"""Every suite under extra-tests/: the marks of the repository's pytest plugin (testing/rsi_pytest.py) are known
in a plain run too, such as make test and make extra-tests, which do not load the plugin, so a marked test runs
there without an unknown-mark warning."""

MARKS = ("cpu", "corpus", "gpu", "modal", "browser", "timing", "tree_scan", "modal_live", "own_group_signal",
         "xdist_spread", "optin_env(*names)")


def pytest_configure(config):
    if config.pluginmanager.has_plugin("rsi_pytest"):
        return
    for mark in MARKS:
        config.addinivalue_line("markers", f"{mark}: a mark of testing/rsi_pytest.py, which tier runs enforce")
