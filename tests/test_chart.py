from chart import make_chart, save_chart

HEIGHTS = [100, 150, 200, 180, 180]
ENERGIES = [90, 60, 40, 10, 30]


def chart_panels(first_finish):
    figure = make_chart(0, HEIGHTS, ENERGIES, first_finish, 120, 100)
    return figure.axes


def points(line):
    return list(zip(line.get_xdata(), line.get_ydata()))


def test_height_stops_before_the_first_finish_and_energy_starts_there():
    top, bottom = chart_panels(first_finish=4)

    random_line, height_line, top_marker = top.lines
    energy_line, bottom_marker = bottom.lines
    assert set(random_line.get_ydata()) == {120}
    assert points(height_line) == [(1, 100), (2, 150), (3, 200)]
    assert points(energy_line) == [(4, 10), (5, 30)]
    assert set(top_marker.get_xdata()) == {4}
    assert set(bottom_marker.get_xdata()) == {4}


def test_run_that_never_finishes():
    top, bottom = chart_panels(first_finish=None)

    _, height_line = top.lines  # no vertical line
    assert points(height_line) == list(zip([1, 2, 3, 4, 5], HEIGHTS))
    assert len(bottom.lines) == 0
    assert [text.get_text() for text in bottom.texts] == ["did not finish"]


def test_finish_in_the_first_generation(tmp_path):
    top, bottom = chart_panels(first_finish=1)
    assert points(top.lines[1]) == []
    assert points(bottom.lines[0]) == list(zip([1, 2, 3, 4, 5], ENERGIES))

    path = tmp_path / "chart.png"
    save_chart(path, 0, HEIGHTS, ENERGIES, 1, 120, 100)
    assert path.stat().st_size > 0
