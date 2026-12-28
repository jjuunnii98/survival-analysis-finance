import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.build_cohort import (
    cause_of,
    classify,
    long_halts,
    parse_xbrl,
    price_features,
    terminal_halt,
)


@pytest.mark.parametrize("reason, cause", [
    ("피흡수합병", "other"),
    ("지주회사(최대주주등)의 완전자회사화 등", "other"),
    ("상장폐지 신청('23.06.28)", "other"),
    ("상장폐지신청('17.02.07)", "other"),
    ("신청에 의한 상장폐지", "other"),
    ("해산 사유 발생", "other"),
    ("해산사유 발생(파산선고)", "distress"),
    ("감사의견 거절(감사범위 제한)", "distress"),
    (None, ""),
])
def test_classify(reason, cause):
    assert classify(reason) == cause


def _prices(close, volume):
    dates = pd.bdate_range(end="2020-12-30", periods=len(close))
    return pd.DataFrame({"Date": dates, "Close": close, "Volume": volume})


def test_momentum_uses_252_trading_day_return():
    f = price_features(_prices(np.r_[[999.0] * 10, np.linspace(100, 150, 253)], 1))
    assert f["price_days"] == 253
    assert f["momentum_12m"] == pytest.approx(0.5)
    assert f["halted"] == 0


def test_long_halt_has_no_volatility():
    f = price_features(_prices(np.full(253, 100.0), 0))
    assert np.isnan(f["price_volatility"])
    assert f["halted"] == 1 and f["halt_share"] == 1


def test_parse_xbrl_prefers_current_consolidated():
    def ctx(i, member, day):
        return (f'<x:context id="{i}"><x:entity><x:segment><d:explicitMember dimension='
                f'"ifrs-full:ConsolidatedAndSeparateFinancialStatementsAxis">ifrs-full:{member}'
                f'</d:explicitMember></x:segment></x:entity><x:period><x:instant>{day}'
                f'</x:instant></x:period></x:context>')
    xml = ('<x:xbrl xmlns:x="http://www.xbrl.org/2003/instance" '
           'xmlns:d="http://xbrl.org/2006/xbrldi" '
           'xmlns:i="http://xbrl.ifrs.org/taxonomy/ifrs-full">'
           + ctx("a", "ConsolidatedMember", "2019-12-31")
           + ctx("b", "ConsolidatedMember", "2018-12-31")
           + ctx("c", "SeparateMember", "2019-12-31")
           + '<i:Assets contextRef="b">1</i:Assets><i:Assets contextRef="a">2</i:Assets>'
             '<i:Assets contextRef="c">3</i:Assets></x:xbrl>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("r.xbrl", xml)
    got = parse_xbrl(buf.getvalue())
    assert got == {"fs_div": "CFS", "period_end": "2019-12-31", "assets": 2.0}


def test_bankruptcy_recorded_as_dissolution_is_distress():
    assert cause_of("117930", "해산 사유 발생") == "distress"


@pytest.mark.parametrize("volume, start", [
    ([1] * 20 + [0] * 30 + [1] * 7, 20),  # halt, then liquidation trading
    ([1] * 20 + [0] * 30, 20),            # halt until delisting
    ([1] * 50, 49),                       # never halted
    ([1] * 5 + [0] * 5 + [1] * 30 + [0] * 9 + [1] * 7, 40),  # earlier halt ignored
])
def test_terminal_halt(volume, start):
    p = _prices(np.full(len(volume), 100.0), volume)
    assert terminal_halt(p) == p["Date"].iloc[start]


def test_long_halts_do_not_run_across_firms():
    a = _prices(np.full(60, 1.0), [1] * 20 + [0] * 40).assign(Symbol="A")
    b = _prices(np.full(60, 1.0), [0] * 40 + [1] * 20).assign(Symbol="B")
    assert long_halts(pd.concat([a, b]), days=60).empty
    got = long_halts(pd.concat([a, b]), days=40)
    assert got["Symbol"].tolist() == ["A", "B"]
    assert got["start"].tolist() == [a["Date"].iloc[20], b["Date"].iloc[0]]
