import pandas as pd
import pytest
from backend.config import AppSettings
from scripts.replay_portfolio import replay


def dataset():
    idx = pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC")
    df = pd.DataFrame(dict(Open=100., High=100.1, Low=99.9, Close=100., Volume=10.,
                           quote_volume=1000., taker_buy_base=5.),index=idx)
    df.loc[idx[-2],"High"] = 107.
    frames = {"BTCUSDT":df,"ETHUSDT":df.copy()}
    signals = {idx[-3]: [dict(symbol=symbol,confidence=90,agreed=False,action="OPEN_LONG",
                     strategy="TREND_PULLBACK",stop_loss=98.,take_profit_1=104.,take_profit_2=106.) for symbol in frames]}
    return frames,signals


def test_shared_cash_single_slot_two_targets_and_approval():
    frames,signals = dataset()
    s = AppSettings()
    s.risk.max_open_positions = 1
    s.trading.slippage_bps = s.trading.taker_fee_rate = 0
    result = replay(frames,signals,settings=s)
    assert result["trades"] == result["peak_positions"] == 1
    assert result["net"] == pytest.approx(375)
    assert replay(frames,signals,settings=s,approved_only=True)["trades"] == 0


def test_portfolio_rejects_missing_bars():
    frames,signals = dataset()
    frames["BTCUSDT"] = frames["BTCUSDT"].iloc[1:]
    with pytest.raises(ValueError,match="gap"):
        replay(frames,signals)
