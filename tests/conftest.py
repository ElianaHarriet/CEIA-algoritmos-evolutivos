import pytest
import fastf1


@pytest.fixture(scope="session")
def spain_2024_profile():
    """Return pre-computed CircuitProfile for Spain 2024."""
    from src.extract_data import extract_circuit_profile
    return extract_circuit_profile("Spain", years=[2024])
