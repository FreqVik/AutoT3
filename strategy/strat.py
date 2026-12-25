import json
from typing import Any

import pandas as pd
from redis.asyncio import Redis
from redis.exceptions import RedisError
from strategy.indicators import Indicators


class Strat1:
    TIMEFRAME = "5m"
    SIGNAL_CHANNEL = "vel_bot"

    def __init__(self, df: pd.DataFrame, adx_min: float = 25.0):
        self.adx_min = adx_min
        self.data = Indicators(df).add_indicators()
        self.data["signal"] = 0

    def long(self) -> pd.DataFrame:
        """Long when price is above EMA50 on a green T3 velocity flip."""
        d = self.data
        d.loc[
            (d["close"] > d["open"])
            & (d["close"] > d["EMA50"])
            & (d["T3_VELOCITY"] > 0)
            & (d["T3_VELOCITY"].shift(1) <= 0),
            "signal",
        ] = 1
        return d

    def short(self) -> pd.DataFrame:
        """Short below EMA50 on a red candle with a red T3 velocity flip."""
        d = self.data
        d.loc[
            (d["close"] < d["open"])
            & (d["close"] < d["EMA50"])
            & (d["T3_VELOCITY"] <= 0)
            & (d["T3_VELOCITY"].shift(1) > 0),
            "signal",
        ] = -1
        return d

    def generate(self) -> pd.DataFrame:
        self.long()
        self.short()
        self.data["position"] = self.data["signal"].shift(1).fillna(0)
        return self.data

    async def publish_latest_signal(
        self,
        redis_client: Redis,
        pair: str,
        timeframe: str,
    ) -> bool:
        """Publish the latest closed-candle signal once."""
        if timeframe != self.TIMEFRAME:
            return False

        generated = self.generate()
        if generated.empty:
            return False

        row = generated.iloc[-1]
        signal = int(row["signal"])
        if signal == 0:
            return False

        direction = "long" if signal == 1 else "short"
        timestamp = row.get("timestamp", generated.index[-1])
        timestamp_value = (
            timestamp.isoformat()
            if hasattr(timestamp, "isoformat")
            else str(timestamp)
        )
        signal_id = f"{pair}:{self.TIMEFRAME}:{timestamp_value}:{direction}"
        indicator_names = (
            "EMA50",
            "VOL_MA",
            "T3_VELOCITY",
            "T3_COLOR",
            "T3_BAR_COLOR",
            "ATR",
            "atr",
            "short_stop",
            "long_stop",
        )
        indicator_values: dict[str, Any] = {}
        for name in indicator_names:
            if name not in row.index or pd.isna(row[name]):
                continue
            value = row[name]
            indicator_values[name] = (
                value.item() if hasattr(value, "item") else value
            )
        candle = {
            "timestamp": timestamp_value,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        payload = {
            "signal_id": signal_id,
            "pair": pair,
            "direction": direction,
            "entry_price": float(row["close"]),
            "candle": candle,
            "indicator_values": indicator_values,
        }

        dedupe_key = f"auto_signals:published:{signal_id}"
        published = await redis_client.set(
            dedupe_key,
            "1",
            nx=True,
            ex=86400 * 7,
        )
        if not published:
            return False

        try:
            await redis_client.publish(self.SIGNAL_CHANNEL, json.dumps(payload))
        except RedisError:
            await redis_client.delete(dedupe_key)
            raise
        return True
