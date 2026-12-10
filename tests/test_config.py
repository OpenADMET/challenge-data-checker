import pytest

from challenge_data_checker.config import (
    ConfigError,
    load_check_config,
    load_config,
    load_public_search_config,
)

BASE_TOML = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.json"

[columns]
smiles_column = "SMILES"
identifier_columns = ["compound_id"]
"""


def write_toml(tmp_path, content):
    path = tmp_path / "config.toml"
    path.write_text(content)
    return path


def test_load_config_applies_defaults(tmp_path):
    config = load_config(write_toml(tmp_path, BASE_TOML))
    assert config.paths.train_files == ["train.csv"]
    assert config.paths.test_files == ["test.csv"]
    assert config.paths.report_output == "report.json"
    assert config.columns.smiles_column == "SMILES"
    assert config.columns.identifier_columns == ["compound_id"]
    assert config.settings.tautomer_standardisation is False
    assert config.settings.strip_salts is True
    assert config.settings.identifier_case_insensitive is False
    assert config.settings.max_train_test_similarity == 1.0
    assert config.settings.fp_radius == 2
    assert config.settings.fp_n_bits == 2048
    assert config.settings.report_format == "json"


def test_load_config_overrides_settings(tmp_path):
    content = BASE_TOML + """
[settings]
tautomer_standardisation = true
strip_salts = false
identifier_case_insensitive = true
max_train_test_similarity = 0.85
fp_radius = 3
fp_n_bits = 1024
report_format = "txt"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.settings.tautomer_standardisation is True
    assert config.settings.strip_salts is False
    assert config.settings.identifier_case_insensitive is True
    assert config.settings.max_train_test_similarity == 0.85
    assert config.settings.fp_radius == 3
    assert config.settings.fp_n_bits == 1024
    assert config.settings.report_format == "txt"


def test_report_format_is_case_insensitive(tmp_path):
    content = BASE_TOML + """
[settings]
report_format = "TXT"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.settings.report_format == "txt"


def test_report_format_inferred_txt_from_extension(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.txt"

[columns]
smiles_column = "SMILES"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.settings.report_format == "txt"


def test_report_format_inferred_json_from_other_extension(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.dat"

[columns]
smiles_column = "SMILES"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.settings.report_format == "json"


def test_report_format_explicit_overrides_txt_extension_inference(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.txt"

[columns]
smiles_column = "SMILES"

[settings]
report_format = "json"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.settings.report_format == "json"


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.toml")


def test_missing_paths_section_raises(tmp_path):
    content = """
[columns]
smiles_column = "SMILES"
"""
    with pytest.raises(ConfigError, match=r"\[paths\]"):
        load_config(write_toml(tmp_path, content))


def test_missing_columns_section_raises(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.json"
"""
    with pytest.raises(ConfigError, match=r"\[columns\]"):
        load_config(write_toml(tmp_path, content))


def test_empty_train_files_raises(tmp_path):
    content = """
[paths]
train_files = []
test_files = ["test.csv"]
report_output = "report.json"

[columns]
smiles_column = "SMILES"
"""
    with pytest.raises(ConfigError, match="must not be empty"):
        load_config(write_toml(tmp_path, content))


def test_identifier_columns_defaults_to_empty(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.json"

[columns]
smiles_column = "SMILES"
"""
    config = load_config(write_toml(tmp_path, content))
    assert config.columns.identifier_columns == []


def test_invalid_similarity_threshold_raises(tmp_path):
    content = BASE_TOML + """
[settings]
max_train_test_similarity = 1.5
"""
    with pytest.raises(ConfigError, match="max_train_test_similarity"):
        load_config(write_toml(tmp_path, content))


def test_invalid_fp_n_bits_raises(tmp_path):
    content = BASE_TOML + """
[settings]
fp_n_bits = 0
"""
    with pytest.raises(ConfigError, match="fp_n_bits"):
        load_config(write_toml(tmp_path, content))


def test_invalid_report_format_raises(tmp_path):
    content = BASE_TOML + """
[settings]
report_format = "yaml"
"""
    with pytest.raises(ConfigError, match="report_format"):
        load_config(write_toml(tmp_path, content))


def test_unknown_section_raises_with_suggestion(tmp_path):
    content = BASE_TOML + """
[setting]
strip_salts = false
"""
    with pytest.raises(
        ConfigError, match=r"Unknown section \[setting\]; did you mean \[settings\]\?"
    ):
        load_config(write_toml(tmp_path, content))


def test_unknown_section_raises_and_lists_allowed_sections(tmp_path):
    """A mistyped section used to be ignored, so its settings fell back to defaults."""
    content = BASE_TOML + """
[thresholds]
max_train_test_similarity = 0.65
"""
    with pytest.raises(
        ConfigError,
        match=r"Unknown section \[thresholds\]\. Allowed sections: "
        r"\[columns\], \[paths\], \[settings\]\.",
    ):
        load_config(write_toml(tmp_path, content))


def test_unknown_setting_key_raises_with_suggestion(tmp_path):
    content = BASE_TOML + """
[settings]
tautomer_standardization = true
"""
    with pytest.raises(
        ConfigError,
        match=r"Unknown key 'tautomer_standardization' in \[settings\]; "
        r"did you mean 'tautomer_standardisation'\?",
    ):
        load_config(write_toml(tmp_path, content))


def test_unknown_paths_key_raises(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.json"
test_file = ["test.csv"]

[columns]
smiles_column = "SMILES"
"""
    with pytest.raises(ConfigError, match=r"Unknown key 'test_file' in \[paths\]"):
        load_config(write_toml(tmp_path, content))


def test_unknown_columns_key_raises(tmp_path):
    content = """
[paths]
train_files = ["train.csv"]
test_files = ["test.csv"]
report_output = "report.json"

[columns]
smiles_column = "SMILES"
identifier_columns = ["compound_id"]
identifiers = ["compound_id"]
"""
    with pytest.raises(ConfigError, match=r"Unknown key 'identifiers' in \[columns\]"):
        load_config(write_toml(tmp_path, content))


def test_check_config_rejects_unknown_setting_key(tmp_path):
    content = """
[paths]
files = ["data.csv"]

[columns]
smiles_column = "SMILES"

[settings]
max_train_test_simlarity = 0.9
"""
    with pytest.raises(
        ConfigError, match=r"Unknown key 'max_train_test_simlarity' in \[settings\]"
    ):
        load_check_config(write_toml(tmp_path, content))


def test_public_search_config_rejects_unknown_public_search_key(tmp_path):
    content = """
[paths]
test_files = ["test.csv"]

[columns]
smiles_column = "SMILES"

[public_search]
chembl_sqlite = "/data/chembl.db"
target_chembl_id = ["CHEMBL340"]
"""
    with pytest.raises(
        ConfigError,
        match=r"Unknown key 'target_chembl_id' in \[public_search\]; "
        r"did you mean 'target_chembl_ids'\?",
    ):
        load_public_search_config(write_toml(tmp_path, content))
