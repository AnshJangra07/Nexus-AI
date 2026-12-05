from nexus_ai.core.config import Settings


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.APP_NAME == "NEXUS AI"
    assert settings.APP_VERSION == "0.1.0"
    assert settings.APP_ENV == "development"
    assert settings.API_V1_PREFIX == "/api/v1"


def test_custom_settings():
    settings = Settings(
        _env_file=None,
        APP_NAME="NEXUS TEST",
        DEBUG=False,
    )

    assert settings.APP_NAME == "NEXUS TEST"
    assert settings.DEBUG is False