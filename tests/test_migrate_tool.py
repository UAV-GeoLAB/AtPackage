"""tools/migrate_atpackage.py, on files downgraded from the current format."""

import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from atpackage import AtPackage, MarkerType
from atpackage.schema.tables import FORMAT_VERSION

_TOOL = Path(__file__).parents[1] / "tools" / "migrate_atpackage.py"
_spec = importlib.util.spec_from_file_location("migrate_atpackage", _TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

# METASHAPE: f, cx, cy, k1, k2, k3, k4, p1, p2, b1, b2.
METASHAPE_PARAMETERS = [3700.0, 2640.0, 1980.0, -0.1, 0.01, 0.002, 0.0003,
                        1e-4, -2e-4, 0.5, -0.25]


def sample() -> AtPackage:
    return AtPackage(
        cameras={
            "name": ["M3M"], "model": [19], "width": [5280], "height": [3956],
            "parameters": [METASHAPE_PARAMETERS],
        },
        images={
            "name": ["A", "B"], "path": ["a.jpg", "b.jpg"], "camera_index": [0, 0],
            "position": [[0, 0, 100], [10, 0, 100]], "rotation": [[np.pi, 0, 0]] * 2,
            "timestamp": ["2026-05-11T07:10:37", None],
        },
        markers={
            "name": ["GCP1", "CHK1"],
            "type": [MarkerType.XYZ_CONTROL, MarkerType.XYZ_CHECK],
            "position": [[1, 2, 3], None],
            "position_prior": [[1.1, 2.1, 3.1], [4, 5, 6]],
            "position_covariance": [np.eye(3) * 0.01] * 2,
        },
        marker_projections={
            "image_index": [0, 1, 1], "marker_index": [0, 0, 1],
            "position": [[10.5, 20.5], [30.5, 40.5], [50.5, 60.5]],
        },
        metadata={"project": "x"},
    )


def _drop_constraints(con: sqlite3.Connection, table: str) -> None:
    con.execute(f"CREATE TABLE _plain AS SELECT * FROM {table} ORDER BY rowid")
    con.execute(f"DROP TABLE {table}")
    con.execute(f"ALTER TABLE _plain RENAME TO {table}")


def downgrade(path: Path, version: str) -> None:
    """Turn a current file into one laid out as format ``version`` was."""
    with closing(sqlite3.connect(path)) as con, con:
        for table in ("cameras", "markers", "marker_projections"):
            _drop_constraints(con, table)
        if version < "0.7":
            con.execute("ALTER TABLE markers RENAME TO gcps")
            con.execute("ALTER TABLE marker_projections RENAME TO gcp_projections")
            con.execute(
                "ALTER TABLE gcp_projections RENAME COLUMN marker_index TO gcp_index"
            )
        if version < "0.6":
            for column in ("model_name", "parameter_count", "parameter_description"):
                con.execute(f"ALTER TABLE cameras DROP COLUMN {column}")
        if version < "0.5":  # 0.4 METASHAPE: f, cx, cy, b1, b2, k1..k4, p1..p4
            f, cx, cy, k1, k2, k3, k4, p1, p2, b1, b2 = METASHAPE_PARAMETERS
            old = np.array([f, cx, cy, b1, b2, k1, k2, k3, k4, p1, p2, 0.0, 0.0])
            con.execute("UPDATE cameras SET parameters = ?", (old.tobytes(),))
        if version < "0.3":
            con.execute(
                "ALTER TABLE gcp_projections RENAME COLUMN gcp_index TO tie_point_index"
            )
        con.execute(
            "UPDATE metadata SET value = ? WHERE key = 'atpackage.format_version'",
            (version,),
        )


@pytest.fixture
def current(tmp_path) -> Path:
    path = tmp_path / "current.at.gpkg"
    sample().to_atpackage(path)
    return path


def assert_same_block(path: Path) -> None:
    expected, block = sample(), AtPackage.from_atpackage(path)
    for table in ("cameras", "images", "markers", "marker_projections"):
        got, want = block.columns(table), expected.columns(table)
        assert list(got) == list(want), table
        for name, values in want.items():
            assert np.ma.getmaskarray(got[name]).tolist() == \
                np.ma.getmaskarray(values).tolist(), (table, name)
            if values.dtype == object:
                assert [np.asarray(v).tolist() if isinstance(v, np.ndarray) else v
                        for v in got[name]] == \
                    [np.asarray(v).tolist() if isinstance(v, np.ndarray) else v
                     for v in values], (table, name)
            else:
                np.testing.assert_array_equal(got[name], values,
                                              err_msg=f"{table}.{name}")
    assert block.metadata == {"project": "x"}
    assert block.crs == expected.crs


def test_steps_reach_the_current_version():
    version = "0.2"
    while version in tool.STEPS:
        version = tool.STEPS[version][0]
    assert version == FORMAT_VERSION  # add a step to the tool on every bump


@pytest.mark.parametrize("version", ["0.2", "0.3", "0.4", "0.5", "0.6"])
def test_migrates_every_older_version(current, tmp_path, version):
    downgrade(current, version)
    with pytest.raises(ValueError, match="not supported"):
        AtPackage.from_atpackage(current)
    out = tmp_path / "new.at.gpkg"
    versions = tool.migrate(current, out)
    assert versions[0] == version and versions[-1] == FORMAT_VERSION
    assert_same_block(out)


def test_current_version_is_rewritten_unchanged(current, tmp_path):
    out = tmp_path / "new.at.gpkg"
    assert tool.migrate(current, out) == [FORMAT_VERSION]
    assert_same_block(out)


def test_in_place_needs_overwrite(current):
    downgrade(current, "0.6")
    with pytest.raises(FileExistsError, match="overwrite"):
        tool.migrate(current, current)
    tool.migrate(current, current, overwrite=True)
    assert_same_block(current)


def test_metashape_p3_p4_stop_the_migration(current, tmp_path):
    downgrade(current, "0.4")
    old = np.array([3700.0, 2640, 1980, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 0])
    with closing(sqlite3.connect(current)) as con, con:
        con.execute("UPDATE cameras SET parameters = ?", (old.tobytes(),))
    with pytest.raises(tool.MigrationError, match="p3 = 1e-06"):
        tool.migrate(current, tmp_path / "new.at.gpkg")
    assert not (tmp_path / "new.at.gpkg").exists()


def test_custom_cameras_of_0_5_are_refused(current, tmp_path):
    downgrade(current, "0.5")
    with closing(sqlite3.connect(current)) as con, con:
        con.execute("UPDATE cameras SET model = -2")
    with pytest.raises(tool.MigrationError, match="CUSTOM"):
        tool.migrate(current, tmp_path / "new.at.gpkg")


def test_unknown_version_is_refused(current, tmp_path):
    downgrade(current, "0.1")
    with pytest.raises(tool.MigrationError, match="no migration from format "
                                                  "version 0.1"):
        tool.migrate(current, tmp_path / "new.at.gpkg")


def test_command_line(current, tmp_path, capsys):
    downgrade(current, "0.6")
    out = tmp_path / "new.at.gpkg"
    assert tool.main([str(current), str(out)]) == 0
    assert f"0.6 -> {FORMAT_VERSION}" in capsys.readouterr().out
    assert tool.main([str(current), str(out)]) == 1  # exists, no --overwrite
    assert "overwrite" in capsys.readouterr().err
