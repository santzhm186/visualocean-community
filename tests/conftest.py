"""Optional legacy integration fixtures. No V5 character pack ships with V6."""
import pytest


@pytest.fixture
def probe_3d_html():
    from v5.contracts import ALPHA11_CHARS_V5_DIR, ALPHA11_OUTPUTS_DIR

    if not (ALPHA11_CHARS_V5_DIR / "G7" / "v5_ocean.pkl").is_file():
        pytest.skip("The legacy V5 live test needs the separate V5 character collection including G7.")
    html = ALPHA11_OUTPUTS_DIR / "test_e2e_probes" / "assembled_3d_lighthouse.html"
    if not html.is_file():
        from test_v5_e2e import test_item4_and_5_assembly_and_cdp_probes

        test_item4_and_5_assembly_and_cdp_probes()
    return html
