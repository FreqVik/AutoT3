from numbers import Integral, Real

import numpy as np
import pandas as pd
import pandas_ta as pta

from mdata.data import DataFrameF


def _ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def _gd(series: pd.Series, length: int, factor: float) -> pd.Series:
    first_ema = _ema(series, length)
    return first_ema * (1.0 + factor) - _ema(first_ema, length) * factor


def _t3(series: pd.Series, length: int, factor: float) -> pd.Series:
    for _ in range(3):
        series = _gd(series, length, factor)
    return series


class Indicators:
    def __init__(self, df: DataFrameF | pd.DataFrame):
        self.df = df.copy()

    def _require(self, result, name: str) -> pd.DataFrame:
        if result is None:  # pandas_ta returns None when history is too short
            raise ValueError(f"Not enough data to compute {name}")
        return result

    def add_adx(self, length: int = 14) -> pd.DataFrame:
        out = self._require(
            pta.adx(self.df["high"], self.df["low"], self.df["close"], length=length),
            "ADX",
        )
        self.df["ADX"] = out[f"ADX_{length}"]
        return self.df

    def supertrend(self, period: int = 7, multiplier: float = 3) -> pd.DataFrame:
        out = self._require(
            pta.supertrend(
                self.df["high"], self.df["low"], self.df["close"],
                length=period, multiplier=multiplier,
            ),
            "Supertrend",
        )
        self.df["SUPERT"] = out[f"SUPERT_{period}_{multiplier}"]
        self.df["SUPERT_DIR"] = out[f"SUPERTd_{period}_{multiplier}"]  # 1 up, -1 down
        return self.df

    def ema100(self) -> pd.DataFrame:
        self.df["EMA100"] = self._require(
            pta.ema(self.df["close"], length=100), "EMA100"
        )
        return self.df

    def ema50(self) -> pd.DataFrame:
        self.df["EMA50"] = self._require(
            pta.ema(self.df["close"], length=50), "EMA50"
        )
        return self.df

    def hvi(self, period: int = 10) -> pd.DataFrame:
        """Volume as a % of the highest volume of the PREVIOUS `period` bars.
        Below 100: not a new high. Above 100: a new high, and by how much
        (e.g. 140 means 40% more volume than any of the last 10 bars)."""
        prev_high = self.df["volume"].rolling(window=period).max().shift(1)
        self.df["HVI"] = self.df["volume"] / prev_high * 100
        return self.df

    def volume_ma(self, period: int = 50) -> pd.DataFrame:
        """Simple moving average of volume (includes the current bar,
        like TradingView's volume MA)."""
        self.df["VOL_MA"] = self.df["volume"].rolling(window=period).mean()
        return self.df

    def atr(self, length: int = 14) -> pd.DataFrame:
        self.df["ATR"] = self._require(
            pta.atr(
                self.df["high"],
                self.df["low"],
                self.df["close"],
                length=length,
            ),
            "ATR",
        )
        return self.df

    def atr_stop_loss(
        self,
        length: int = 14,
        smoothing: str = "RMA",
        multiplier: float = 1.5,
        short_src: str = "high",
        long_src: str = "low",
    ) -> pd.DataFrame:
        """Add ATR-based short and long stop levels to the instance dataframe."""
        if length < 1:
            raise ValueError("length must be at least 1")

        high, low = self.df["high"], self.df["low"]
        prev_close = self.df["close"].shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)

        method = smoothing.upper()
        if method == "RMA":
            seeded = tr.astype(float)
            seeded.iloc[:length - 1] = np.nan
            if len(tr) >= length:
                seeded.iloc[length - 1] = tr.iloc[:length].mean()
            smoothed = seeded.ewm(alpha=1 / length, adjust=False).mean()
        elif method == "SMA":
            smoothed = tr.rolling(length).mean()
        elif method == "EMA":
            smoothed = tr.ewm(span=length, adjust=False).mean()
        elif method == "WMA":
            weights = np.arange(1, length + 1)
            smoothed = tr.rolling(length).apply(
                lambda window: np.dot(window, weights) / weights.sum(), raw=True
            )
        else:
            raise ValueError("smoothing must be 'RMA', 'SMA', 'EMA' or 'WMA'")

        atr = smoothed * multiplier
        self.df["atr"] = atr
        self.df["short_stop"] = self.df[short_src] + atr
        self.df["long_stop"] = self.df[long_src] - atr
        return self.df

    def add_indicators(self) -> pd.DataFrame:
        #self.add_adx()
        #self.supertrend()
        #self.ema100()
        self.ema50()
        #self.hvi()
        self.volume_ma()
        self.atr_stop_loss()
        self.t3_velocity()
        return self.df

    def t3_velocity(
        self,
        length: int = 14,
        vfactor: float = 1.0,
        show_bar_color: bool = True,
    ) -> pd.DataFrame:
        """Calculate T3 Velocity.

        Args:
            length: EMA length (integer >= 1).
            vfactor: Volume factor (finite number).
            show_bar_color: Whether to fill the bar_color column.

        Returns:
            The instance dataframe with T3 velocity and colour columns added.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: An argument has an invalid value.
        """
        close = self.df["close"]
        if not isinstance(close, pd.Series):
            raise TypeError("close must be a pandas Series")
        if close.empty:
            raise ValueError("close must not be empty")
        if (pd.api.types.is_bool_dtype(close)
                or pd.api.types.is_complex_dtype(close)
                or not pd.api.types.is_numeric_dtype(close)):
            raise TypeError("close must have a real numeric dtype")
        if not close.index.is_unique or not close.index.is_monotonic_increasing:
            raise ValueError("close index must be unique and sorted oldest to newest")
        if isinstance(length, bool) or not isinstance(length, Integral):
            raise TypeError("length must be an integer")
        if length < 1:
            raise ValueError("length must be >= 1")
        if isinstance(vfactor, bool) or not isinstance(vfactor, Real):
            raise TypeError("vfactor must be a real number")
        if not np.isfinite(vfactor):
            raise ValueError("vfactor must be finite")
        if not isinstance(show_bar_color, bool):
            raise TypeError("show_bar_color must be a bool")

        # Converts nullable dtypes too, and never modifies the caller's data
        data = pd.Series(
            close.to_numpy(dtype=float, na_value=np.nan, copy=True),
            index=close.index,
        )
        if not np.isfinite(data).all():
            raise ValueError("close contains NaN or infinite values; clean it first")

        first = _t3(data, int(length), float(vfactor))
        second = _t3(data, int(length), float(vfactor) / 2.0)
        velocity = first - second.shift(1)

        if np.isinf(velocity.iloc[1:]).any():
            raise ValueError("calculation overflowed; check close and vfactor")

        # As in Pine, anything not > 0 (including zero) is red
        colors = pd.Series(
            np.where(velocity > 0, "green", "red"), index=data.index, dtype=object
        )
        color = colors.where(velocity.notna(), None)
        # Pine's barcolor also paints the first (na) bar red
        bar_color = colors if show_bar_color else pd.Series(
            None, index=data.index, dtype=object
        )

        self.df["T3_VELOCITY"] = velocity
        self.df["T3_COLOR"] = color
        self.df["T3_BAR_COLOR"] = bar_color
        return self.df