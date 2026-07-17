import pytest
import fastf1


@pytest.fixture(scope="session")
def spain_2024_session():
    """Return a cached FastF1 session for Spain 2024 Race."""
    session = fastf1.get_session(2024, 'Spain', 'R')
    session.load(telemetry=False, weather=True)
    return session
