"""
╔══════════════════════════════════════════════════════════════╗
║   SELF-AWARE TREND SYSTEM (SATS) — Python MT5 Trading Bot   ║
║   Translated from Pine Script by WillyAlgoTrader             ║
║   + ML Filter (Random Forest + Feature Engineering)          ║
╚══════════════════════════════════════════════════════════════╝

СТРУКТУРА:
  1. Конфигурация
  2. Индикаторы (ATR, ER, TQI, SuperTrend)
  3. ML Фильтр (RandomForest + обучение на истории)
  4. Управление ордерами MT5
  5. Главный цикл бота

УСТАНОВКА:
  pip install MetaTrader5 pandas numpy scikit-learn ta joblib schedule
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import logging
import joblib
import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# ══════════════════════════════════════════════════════════════
# 1. КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════

@dataclass
class BotConfig:
    # MT5 подключение
    mt5_login:      int   = 0           # Ваш логин MT5
    mt5_password:   str   = ""          # Ваш пароль MT5
    mt5_server:     str   = ""          # Сервер брокера (например "ICMarkets-Demo")

    # Торговые параметры
    symbol:         str   = "EURUSD"
    timeframe:      int   = mt5.TIMEFRAME_H1   # H1 по умолчанию
    lot_size:       float = 0.01
    magic_number:   int   = 202501

    # SATS параметры (из Pine Script)
    preset:         str   = "Default"   # Auto / Scalping / Default / Swing / Crypto 24/7
    atr_len:        int   = 14
    base_mult:      float = 2.0
    er_length:      int   = 20
    adapt_strength: float = 0.5
    atr_baseline_len: int = 100

    # TQI параметры
    use_tqi:        bool  = True
    quality_strength: float = 0.4
    quality_curve:  float = 1.5
    use_asym_bands: bool  = True
    asym_strength:  float = 0.5
    use_eff_atr:    bool  = True
    use_char_flip:  bool  = True
    char_flip_min_age: int = 5
    char_flip_high: float = 0.55
    char_flip_low:  float = 0.25

    # TQI веса
    tqi_weight_er:     float = 0.35
    tqi_weight_vol:    float = 0.20
    tqi_weight_struct: float = 0.25
    tqi_weight_mom:    float = 0.20
    tqi_struct_len:    int   = 20
    tqi_mom_len:       int   = 10

    # Risk Management
    sl_atr_mult:    float = 1.5
    tp1_r:          float = 1.0
    tp2_r:          float = 2.0
    tp3_r:          float = 3.0

    # RSI / Volume
    rsi_len:        int   = 14
    rsi_ob:         int   = 70
    rsi_os:         int   = 30
    vol_len:        int   = 20

    # ML Фильтр
    use_ml_filter:  bool  = True
    ml_min_proba:   float = 0.60        # Минимальная уверенность ML для входа
    ml_retrain_every: int = 50          # Переобучение каждые N свечей
    ml_min_samples: int   = 100         # Минимум данных для обучения
    ml_model_path:  str   = "sats_ml_model.pkl"

    # Прочее
    warmup_bars:    int   = 100
    max_bars_back:  int   = 500
    loop_sleep:     float = 1.0         # секунды между проверками


# Пресеты (как в Pine Script)
PRESETS = {
    "Scalping":    {"atr_len": 10, "base_mult": 1.5, "er_length": 14, "rsi_len": 9,  "sl_atr_mult": 1.0},
    "Default":     {"atr_len": 14, "base_mult": 2.0, "er_length": 20, "rsi_len": 14, "sl_atr_mult": 1.5},
    "Swing":       {"atr_len": 21, "base_mult": 2.5, "er_length": 30, "rsi_len": 21, "sl_atr_mult": 2.0},
    "Crypto 24/7": {"atr_len": 14, "base_mult": 2.8, "er_length": 20, "rsi_len": 14, "sl_atr_mult": 2.5},
}

# ══════════════════════════════════════════════════════════════
# 2. ЛОГИРОВАНИЕ
# ══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("sats_bot.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("SATS")

# ══════════════════════════════════════════════════════════════
# 3. ИНДИКАТОРЫ (перевод с Pine Script)
# ══════════════════════════════════════════════════════════════

class Indicators:

    @staticmethod
    def atr(df: pd.DataFrame, length: int) -> pd.Series:
        """Average True Range"""
        high = df["high"]
        low  = df["low"]
        close_prev = df["close"].shift(1)
        tr = pd.concat([
            high - low,
            (high - close_prev).abs(),
            (low  - close_prev).abs()
        ], axis=1).max(axis=1)
        return tr.ewm(span=length, adjust=False).mean()

    @staticmethod
    def efficiency_ratio(close: pd.Series, length: int) -> pd.Series:
        """Kaufman Efficiency Ratio (ER)"""
        change = close.diff(length).abs()
        volatility = close.diff().abs().rolling(length).sum()
        er = change / volatility.replace(0, np.nan)
        return er.fillna(0).clip(0, 1)

    @staticmethod
    def rsi(close: pd.Series, length: int) -> pd.Series:
        """Relative Strength Index"""
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(com=length - 1, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(com=length - 1, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def volume_z(df: pd.DataFrame, length: int) -> pd.Series:
        """Volume Z-score"""
        v_mean = df["tick_volume"].rolling(length).mean()
        v_std  = df["tick_volume"].rolling(length).std()
        return ((df["tick_volume"] - v_mean) / v_std.replace(0, np.nan)).fillna(0)

    @staticmethod
    def calc_tqi(df: pd.DataFrame, cfg: BotConfig) -> pd.Series:
        """
        Trend Quality Index (TQI) — 4 компонента как в Pine Script:
          - ER (Efficiency Ratio)
          - Volatility regime
          - Price Structure
          - Momentum Persistence
        """
        close = df["close"]
        er    = Indicators.efficiency_ratio(close, cfg.er_length)

        # Vol component
        atr_val  = Indicators.atr(df, cfg.atr_len)
        atr_base = atr_val.rolling(cfg.atr_baseline_len).mean()
        vol_ratio = (atr_val / atr_base.replace(0, np.nan)).fillna(1)
        tqi_vol = vol_ratio.clip(0.6, 1.8).apply(lambda x: (x - 0.6) / (1.8 - 0.6))

        # Structure component
        struct_hi = df["high"].rolling(cfg.tqi_struct_len).max()
        struct_lo = df["low"].rolling(cfg.tqi_struct_len).min()
        struct_range = (struct_hi - struct_lo).replace(0, np.nan)
        price_pos = (close - struct_lo) / struct_range
        tqi_struct = ((price_pos - 0.5).abs() * 2).clip(0, 1)

        # Momentum persistence
        def mom_persist(s, n):
            window_change = s.diff(n)
            aligned = pd.Series(index=s.index, dtype=float)
            for i in range(n, len(s)):
                wc = window_change.iloc[i]
                count = 0
                for j in range(n):
                    bc = s.iloc[i - j] - s.iloc[i - j - 1]
                    if (wc > 0 and bc > 0) or (wc < 0 and bc < 0):
                        count += 1
                aligned.iloc[i] = count / n
            return aligned

        tqi_mom = mom_persist(close, cfg.tqi_mom_len)

        # Weighted sum
        w_sum = cfg.tqi_weight_er + cfg.tqi_weight_vol + cfg.tqi_weight_struct + cfg.tqi_weight_mom
        tqi = (
            er         * cfg.tqi_weight_er     +
            tqi_vol    * cfg.tqi_weight_vol    +
            tqi_struct * cfg.tqi_weight_struct +
            tqi_mom    * cfg.tqi_weight_mom
        ) / (w_sum if w_sum > 0 else 1)

        return tqi.clip(0, 1)


class SATSCore:
    """
    Основная логика SuperTrend из Pine Script — адаптивный SuperTrend
    с TQI модуляцией и асимметричными бандами.
    """

    EWMA_ALPHA       = 0.2
    MULT_SMOOTH_ALPHA = 0.15
    ER_LOW  = 0.25
    ER_HIGH = 0.50

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        # применяем пресет
        if cfg.preset in PRESETS and cfg.preset != "Custom":
            p = PRESETS[cfg.preset]
            for k, v in p.items():
                setattr(self.cfg, k, v)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:

        cfg = self.cfg
        close = df["close"]
        high  = df["high"]
        low   = df["low"]
        n     = len(df)

        # — Базовые индикаторы —
        raw_atr  = Indicators.atr(df, cfg.atr_len)
        atr_base = raw_atr.rolling(cfg.atr_baseline_len).mean()
        vol_ratio = (raw_atr / atr_base.replace(0, np.nan)).fillna(1)
        er        = Indicators.efficiency_ratio(close, cfg.er_length)
        rsi       = Indicators.rsi(close, cfg.rsi_len)
        vol_z     = Indicators.volume_z(df, cfg.vol_len)

        # — Эффективный ATR —
        eff_atr = raw_atr * (0.5 + 0.5 * er) if cfg.use_eff_atr else raw_atr

        # — TQI —
        tqi = Indicators.calc_tqi(df, cfg) if cfg.use_tqi else pd.Series(0.5, index=df.index)

        # — Legacy адаптация —
        adapt_factor = 1.0 + cfg.adapt_strength * (0.5 - er) if True else 1.0

        # — TQI мультипликатор —
        quality_dev = (1.0 - tqi) ** cfg.quality_curve
        tqi_mult    = 1.0 - cfg.quality_strength + cfg.quality_strength * (0.6 + 0.8 * quality_dev)
        sym_mult    = cfg.base_mult * adapt_factor * tqi_mult

        # — Асимметричные банды —
        active_mult_raw  = sym_mult.copy()
        passive_mult_raw = sym_mult.copy()
        if cfg.use_asym_bands:
            asym_tighten = 1.0 - cfg.asym_strength * tqi * 0.3
            asym_widen   = 1.0 + cfg.asym_strength * tqi * 0.4
            active_mult_raw  = sym_mult * asym_tighten
            passive_mult_raw = sym_mult * asym_widen

        # — Сглаживание мультипликаторов —
        active_mult  = active_mult_raw.ewm(alpha=self.MULT_SMOOTH_ALPHA, adjust=False).mean()
        passive_mult = passive_mult_raw.ewm(alpha=self.MULT_SMOOTH_ALPHA, adjust=False).mean()

        # — SuperTrend расчёт (итерационно, как в Pine Script) —
        st_trend  = np.ones(n, dtype=int)
        lower_band = np.full(n, np.nan)
        upper_band = np.full(n, np.nan)
        trend_start_bar = np.zeros(n, dtype=int)

        for i in range(1, n):
            prev_trend = st_trend[i - 1]
            lo_mult = active_mult.iloc[i] if prev_trend == 1 else passive_mult.iloc[i]
            up_mult = passive_mult.iloc[i] if prev_trend == 1 else active_mult.iloc[i]

            src    = close.iloc[i]
            atr_i  = eff_atr.iloc[i]
            lb_raw = src - lo_mult * atr_i
            ub_raw = src + up_mult * atr_i

            # Ratchet logic
            if not np.isnan(lower_band[i - 1]):
                lower_band[i] = lb_raw if close.iloc[i - 1] <= lower_band[i - 1] else max(lb_raw, lower_band[i - 1])
            else:
                lower_band[i] = lb_raw

            if not np.isnan(upper_band[i - 1]):
                upper_band[i] = ub_raw if close.iloc[i - 1] >= upper_band[i - 1] else min(ub_raw, upper_band[i - 1])
            else:
                upper_band[i] = ub_raw

            # Flip условия
            price_flip_up   = prev_trend == -1 and close.iloc[i] > upper_band[i - 1]
            price_flip_down = prev_trend ==  1 and close.iloc[i] < lower_band[i - 1]

            # Char-flip (качество тренда обвалилось)
            trend_age = i - trend_start_bar[i - 1]
            prev_tqi  = tqi.iloc[i - 1] if i > 0 else 0.5
            cur_tqi   = tqi.iloc[i]
            char_cond_base = (cfg.use_char_flip and cfg.use_tqi and
                              prev_tqi > cfg.char_flip_high and
                              cur_tqi  < cfg.char_flip_low  and
                              trend_age >= cfg.char_flip_min_age)
            char_flip_down = char_cond_base and prev_trend ==  1 and close.iloc[i] < src
            char_flip_up   = char_cond_base and prev_trend == -1 and close.iloc[i] > src

            final_flip_up   = price_flip_up   or char_flip_up
            final_flip_down = price_flip_down or char_flip_down

            if final_flip_up:
                st_trend[i] = 1
                trend_start_bar[i] = i
            elif final_flip_down:
                st_trend[i] = -1
                trend_start_bar[i] = i
            else:
                st_trend[i] = prev_trend
                trend_start_bar[i] = trend_start_bar[i - 1]

        st_line = np.where(st_trend == 1, lower_band, upper_band)

        flip_up   = (st_trend == 1)  & (np.roll(st_trend, 1) == -1)
        flip_down = (st_trend == -1) & (np.roll(st_trend, 1) == 1)
        flip_up[0]   = False
        flip_down[0] = False

        # — Собираем результат —
        result = df.copy()
        result["st_trend"]   = st_trend
        result["st_line"]    = st_line
        result["lower_band"] = lower_band
        result["upper_band"] = upper_band
        result["flip_up"]    = flip_up
        result["flip_down"]  = flip_down
        result["tqi"]        = tqi.values
        result["er"]         = er.values
        result["rsi"]        = rsi.values
        result["vol_z"]      = vol_z.values
        result["vol_ratio"]  = vol_ratio.values
        result["atr"]        = raw_atr.values
        result["eff_atr"]    = eff_atr.values

        # — Уровни SL/TP при сигнале —
        result["entry"] = np.nan
        result["sl"]    = np.nan
        result["tp1"]   = np.nan
        result["tp2"]   = np.nan
        result["tp3"]   = np.nan

        pivot_hi = df["high"].rolling(cfg.rsi_len).max()
        pivot_lo = df["low"].rolling(cfg.rsi_len).min()

        for i in range(len(result)):
            row = result.iloc[i]
            atr_i = row["atr"]
            entry = row["close"]

            if row["flip_up"]:
                sl_base = pivot_lo.iloc[i]
                raw_sl  = sl_base - cfg.sl_atr_mult * atr_i
                min_sl  = entry - cfg.sl_atr_mult * atr_i
                sl      = min(raw_sl, min_sl)
                risk    = entry - sl
                result.at[result.index[i], "entry"] = entry
                result.at[result.index[i], "sl"]    = sl
                result.at[result.index[i], "tp1"]   = entry + risk * cfg.tp1_r
                result.at[result.index[i], "tp2"]   = entry + risk * cfg.tp2_r
                result.at[result.index[i], "tp3"]   = entry + risk * cfg.tp3_r

            elif row["flip_down"]:
                sl_base = pivot_hi.iloc[i]
                raw_sl  = sl_base + cfg.sl_atr_mult * atr_i
                min_sl  = entry + cfg.sl_atr_mult * atr_i
                sl      = max(raw_sl, min_sl)
                risk    = sl - entry
                result.at[result.index[i], "entry"] = entry
                result.at[result.index[i], "sl"]    = sl
                result.at[result.index[i], "tp1"]   = entry - risk * cfg.tp1_r
                result.at[result.index[i], "tp2"]   = entry - risk * cfg.tp2_r
                result.at[result.index[i], "tp3"]   = entry - risk * cfg.tp3_r

        return result


# ══════════════════════════════════════════════════════════════
# 4. ML ФИЛЬТР
# ══════════════════════════════════════════════════════════════

class MLFilter:
    """
    ML фильтр для улучшения качества сигналов SATS.

    Идея: берём исторические сигналы BUY/SELL, считаем «результат»
    (прибыльный/убыточный), обучаем классификатор на фичах момента сигнала.
    Перед открытием ордера спрашиваем ML — разрешить ли вход.

    ФИЧИ (features):
      - TQI, ER, RSI, Vol Z, Vol Ratio
      - ATR percentile (нормализованный)
      - Направление сигнала (1 / -1)
      - Расстояние цены до ST-линии (в ATR)
      - Скорость изменения TQI (diff 3 бара)
      - Режим рынка (choppy=0, mixed=1, trending=2)

    ЦЕЛЬ (target):
      1 = сигнал привёл к прибыли (хотя бы TP1)
      0 = стоп-лосс или timeout без прибыли
    """

    FEATURE_NAMES = [
        "tqi", "er", "rsi_norm", "vol_z_clip", "vol_ratio",
        "atr_pct", "signal_dir", "dist_to_st", "tqi_speed", "regime"
    ]

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg
        self.model: Optional[Pipeline] = None
        self.is_trained = False
        self.train_data: list = []   # список (features, label)
        self._bars_since_train = 0

        # Пробуем загрузить сохранённую модель
        if os.path.exists(cfg.ml_model_path):
            try:
                saved = joblib.load(cfg.ml_model_path)
                self.model     = saved["model"]
                self.train_data = saved.get("train_data", [])
                self.is_trained = True
                log.info(f" ML модель загружена: {cfg.ml_model_path} | Образцов: {len(self.train_data)}")
            except Exception as e:
                log.warning(f"Не удалось загрузить ML модель: {e}")

    def _build_model(self):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42
            ))
        ])

    def extract_features(self, row: pd.Series) -> np.ndarray:
        """Извлекает вектор фич из одной строки DataFrame."""
        tqi       = float(row.get("tqi", 0.5))
        er        = float(row.get("er", 0.5))
        rsi       = float(row.get("rsi", 50))
        vol_z     = float(row.get("vol_z", 0))
        vol_ratio = float(row.get("vol_ratio", 1))
        atr       = float(row.get("atr", 1))
        close     = float(row.get("close", 1))
        st_line   = float(row.get("st_line", close))
        st_trend  = int(row.get("st_trend", 1))

        # TQI скорость — требует контекст, упрощаем до 0 здесь
        tqi_speed = float(row.get("tqi_speed", 0))

        rsi_norm    = (rsi - 50) / 50          # -1..1
        vol_z_clip  = np.clip(vol_z, -3, 3) / 3  # -1..1
        atr_pct     = atr / close if close > 0 else 0
        signal_dir  = 1.0 if row.get("flip_up", False) else -1.0
        dist_to_st  = abs(close - st_line) / atr if atr > 0 else 0

        # Режим рынка
        if er < 0.25:   regime = 0
        elif er < 0.50: regime = 1
        else:           regime = 2

        return np.array([
            tqi, er, rsi_norm, vol_z_clip, vol_ratio,
            atr_pct, signal_dir, dist_to_st, tqi_speed, regime
        ], dtype=float)

    def add_training_sample(self, features: np.ndarray, label: int):
        """Добавляет обучающий пример (вызывать после закрытия сделки)."""
        self.train_data.append((features, label))
        # Ограничиваем размер буфера
        if len(self.train_data) > 2000:
            self.train_data = self.train_data[-2000:]

    def train(self):
        """Обучает модель на накопленных данных."""
        if len(self.train_data) < self.cfg.ml_min_samples:
            log.info(f" ML: мало данных ({len(self.train_data)}/{self.cfg.ml_min_samples}), обучение пропущено")
            return

        X = np.array([d[0] for d in self.train_data])
        y = np.array([d[1] for d in self.train_data])

        unique, counts = np.unique(y, return_counts=True)
        log.info(f" ML: обучение | Образцов: {len(y)} | Классы: {dict(zip(unique, counts))}")

        self.model = self._build_model()
        self.model.fit(X, y)

        # Cross-validation
        try:
            scores = cross_val_score(self.model, X, y, cv=5, scoring="accuracy")
            log.info(f" ML: CV accuracy = {scores.mean():.3f} ± {scores.std():.3f}")
        except Exception:
            pass

        self.is_trained = True

        # Сохраняем
        joblib.dump({"model": self.model, "train_data": self.train_data}, self.cfg.ml_model_path)
        log.info(f" ML модель сохранена: {self.cfg.ml_model_path}")

    def predict(self, features: np.ndarray) -> tuple[bool, float]:
        """
        Возвращает (разрешить_вход, вероятность_успеха).
        Если модель не обучена — пропускает все сигналы.
        """
        if not self.is_trained or self.model is None:
            return True, 1.0   # без фильтра пока нет данных

        proba = self.model.predict_proba(features.reshape(1, -1))[0]
        # proba[1] = вероятность класса "прибыльный сигнал"
        win_proba = proba[1] if len(proba) > 1 else proba[0]
        allow = win_proba >= self.cfg.ml_min_proba
        return allow, float(win_proba)

    def maybe_retrain(self, bar_count: int):
        """Переобучает модель каждые N баров."""
        self._bars_since_train += 1
        if self._bars_since_train >= self.cfg.ml_retrain_every:
            self._bars_since_train = 0
            self.train()


# ══════════════════════════════════════════════════════════════
# 5. MT5 МЕНЕДЖЕР ОРДЕРОВ
# ══════════════════════════════════════════════════════════════

class MT5Manager:
    """Управление подключением и ордерами в MetaTrader 5."""

    def __init__(self, cfg: BotConfig):
        self.cfg = cfg

    def connect(self) -> bool:
        if not mt5.initialize():
            log.error(" MT5 не инициализирован")
            return False

        if self.cfg.mt5_login:
            ok = mt5.login(self.cfg.mt5_login, self.cfg.mt5_password, self.cfg.mt5_server)
            if not ok:
                log.error(f" Ошибка входа MT5: {mt5.last_error()}")
                return False

        info = mt5.account_info()
        log.info(f" MT5 подключён | Логин: {info.login} | Баланс: {info.balance} {info.currency}")
        return True

    def disconnect(self):
        mt5.shutdown()
        log.info("MT5 отключён")

    def get_candles(self, symbol: str, timeframe: int, count: int) -> Optional[pd.DataFrame]:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            log.error(f"Нет данных для {symbol}")
            return None
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df.set_index("time", inplace=True)
        df.rename(columns={"open": "open", "high": "high", "low": "low",
                            "close": "close", "tick_volume": "tick_volume"}, inplace=True)
        return df

    def get_open_position(self, symbol: str, magic: int) -> Optional[object]:
        positions = mt5.positions_get(symbol=symbol)
        if positions:
            for pos in positions:
                if pos.magic == magic:
                    return pos
        return None

    def open_buy(self, symbol: str, lot: float, sl: float, tp: float, magic: int, comment: str = "SATS_BUY") -> bool:
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            log.error(f"Нет тика для {symbol}")
            return False

        price = tick.ask
        request = {
            "action":    mt5.TRADE_ACTION_DEAL,
            "symbol":    symbol,
            "volume":    lot,
            "type":      mt5.ORDER_TYPE_BUY,
            "price":     price,
            "sl":        round(sl, 5),
            "tp":        round(tp, 5),
            "magic":     magic,
            "comment":   comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"BUY открыт | Тикет: {result.order} | Цена: {price:.5f} | SL: {sl:.5f} | TP: {tp:.5f}")
            return True
        else:
            log.error(f" Ошибка BUY: {result.retcode} — {result.comment}")
            return False

    def open_sell(self, symbol: str, lot: float, sl: float, tp: float, magic: int, comment: str = "SATS_SELL") -> bool:
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            log.error(f"Нет тика для {symbol}")
            return False

        price = tick.bid
        request = {
            "action":    mt5.TRADE_ACTION_DEAL,
            "symbol":    symbol,
            "volume":    lot,
            "type":      mt5.ORDER_TYPE_SELL,
            "price":     price,
            "sl":        round(sl, 5),
            "tp":        round(tp, 5),
            "magic":     magic,
            "comment":   comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f" SELL открыт | Тикет: {result.order} | Цена: {price:.5f} | SL: {sl:.5f} | TP: {tp:.5f}")
            return True
        else:
            log.error(f" Ошибка SELL: {result.retcode} — {result.comment}")
            return False

    def close_position(self, position) -> bool:
        """Закрывает открытую позицию."""
        tick = mt5.symbol_info_tick(position.symbol)
        if not tick:
            return False

        order_type = mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price      = tick.bid if position.type == mt5.ORDER_TYPE_BUY else tick.ask

        request = {
            "action":    mt5.TRADE_ACTION_DEAL,
            "symbol":    position.symbol,
            "volume":    position.volume,
            "type":      order_type,
            "position":  position.ticket,
            "price":     price,
            "magic":     position.magic,
            "comment":   "SATS_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"Позиция {position.ticket} закрыта | Прибыль: {position.profit:.2f}")
            return True
        else:
            log.error(f" Ошибка закрытия: {result.retcode} — {result.comment}")
            return False

    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        """Модифицирует SL/TP открытой позиции."""
        request = {
            "action":   mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl":       round(sl, 5),
            "tp":       round(tp, 5),
        }
        result = mt5.order_send(request)
        return result.retcode == mt5.TRADE_RETCODE_DONE


# ══════════════════════════════════════════════════════════════
# 6. ТРЕЙДИНГ БОТ — ГЛАВНЫЙ КЛАСС
# ══════════════════════════════════════════════════════════════

class SATSBot:
    """
    Главный бот: объединяет SATS индикаторы + ML фильтр + MT5 ордера.

    Логика:
      1. Каждую новую свечу пересчитываем SATS
      2. При flip_up  → проверяем ML → открываем BUY
      3. При flip_down → закрываем BUY (если есть) → проверяем ML → открываем SELL
      4. При flip_up  → закрываем SELL (если есть) → открываем BUY
      5. Результат закрытой сделки → добавляем в ML тренировочные данные
    """

    def __init__(self, cfg: BotConfig):
        self.cfg    = cfg
        self.mt5    = MT5Manager(cfg)
        self.sats   = SATSCore(cfg)
        self.ml     = MLFilter(cfg)

        self._last_bar_time = None
        self._pending_ml_sample: Optional[dict] = None   # {features, entry, sl, direction}
        self._bar_count = 0

        log.info("=" * 60)
        log.info("  SATS BOT — Self-Aware Trend System + ML Filter")
        log.info(f"  Символ: {cfg.symbol} | Пресет: {cfg.preset} | Лот: {cfg.lot_size}")
        log.info(f"  ML фильтр: {'ВКЛ' if cfg.use_ml_filter else 'ВЫКЛ'} | Мин. уверенность: {cfg.ml_min_proba:.0%}")
        log.info("=" * 60)

    def run(self):
        """Запускает основной цикл бота."""
        if not self.mt5.connect():
            return

        log.info(" Бот запущен. Ожидаю свечи...")

        try:
            while True:
                self._tick()
                time.sleep(self.cfg.loop_sleep)
        except KeyboardInterrupt:
            log.info(" Остановка бота...")
        finally:
            self.mt5.disconnect()

    def _tick(self):
        """Одна итерация — проверка новой свечи и принятие решения."""
        df = self.mt5.get_candles(self.cfg.symbol, self.cfg.timeframe, self.cfg.max_bars_back)
        if df is None or len(df) < self.cfg.warmup_bars:
            return

        # Проверяем — есть ли новая свечь
        last_time = df.index[-2]   # -2 потому что последняя свеча ещё не закрыта
        if last_time == self._last_bar_time:
            return

        self._last_bar_time = last_time
        self._bar_count += 1
        log.info(f" Новая свеча: {last_time} | Bar #{self._bar_count}")

        # Вычисляем SATS на закрытых данных (без последней свечи)
        df_closed = df.iloc[:-1].copy()

        # Добавляем TQI speed
        result = self.sats.compute(df_closed)
        result["tqi_speed"] = result["tqi"].diff(3).fillna(0)

        # Берём последнюю строку (свежий сигнал)
        last = result.iloc[-1]

        flip_up   = bool(last["flip_up"])
        flip_down = bool(last["flip_down"])

        # — Проверяем результат предыдущей сделки для ML обратной связи —
        self._check_closed_trade_feedback(last)

        # — Переобучение ML —
        self.ml.maybe_retrain(self._bar_count)

        # — Открытая позиция —
        position = self.mt5.get_open_position(self.cfg.symbol, self.cfg.magic_number)

        # — FLIP UP → BUY сигнал —
        if flip_up:
            log.info(f" SATS BUY сигнал | TQI={last['tqi']:.3f} | ER={last['er']:.3f} | RSI={last['rsi']:.1f}")

            # Закрываем SELL если есть
            if position and position.type == mt5.ORDER_TYPE_SELL:
                log.info(" Закрываю SELL перед BUY...")
                self._record_trade_result(position, result)
                self.mt5.close_position(position)
                position = None

            # Открываем BUY только если нет позиции
            if position is None:
                features = self.ml.extract_features(last)
                allow, proba = self.ml.predict(features)

                if self.cfg.use_ml_filter and not allow:
                    log.info(f" ML заблокировал BUY | Уверенность: {proba:.1%} < {self.cfg.ml_min_proba:.1%}")
                else:
                    log.info(f" ML разрешил BUY | Уверенность: {proba:.1%}")
                    sl  = float(last["sl"])
                    tp1 = float(last["tp1"])

                    if not np.isnan(sl) and not np.isnan(tp1):
                        ok = self.mt5.open_buy(
                            self.cfg.symbol, self.cfg.lot_size,
                            sl, tp1, self.cfg.magic_number,
                            comment=f"SATS_BUY_TQI{last['tqi']:.2f}"
                        )
                        if ok:
                            self._pending_ml_sample = {
                                "features":  features,
                                "direction": 1,
                                "entry":     float(last["entry"]),
                                "sl":        sl,
                                "tp1":       tp1
                            }
                    else:
                        log.warning(" SL/TP не рассчитаны, пропускаю BUY")

        # — FLIP DOWN → SELL сигнал —
        elif flip_down:
            log.info(f" SATS SELL сигнал | TQI={last['tqi']:.3f} | ER={last['er']:.3f} | RSI={last['rsi']:.1f}")

            # Закрываем BUY если есть
            if position and position.type == mt5.ORDER_TYPE_BUY:
                log.info(" Закрываю BUY перед SELL...")
                self._record_trade_result(position, result)
                self.mt5.close_position(position)
                position = None

            # Открываем SELL только если нет позиции
            if position is None:
                features = self.ml.extract_features(last)
                allow, proba = self.ml.predict(features)

                if self.cfg.use_ml_filter and not allow:
                    log.info(f" ML заблокировал SELL | Уверенность: {proba:.1%} < {self.cfg.ml_min_proba:.1%}")
                else:
                    log.info(f" ML разрешил SELL | Уверенность: {proba:.1%}")
                    sl  = float(last["sl"])
                    tp1 = float(last["tp1"])

                    if not np.isnan(sl) and not np.isnan(tp1):
                        ok = self.mt5.open_sell(
                            self.cfg.symbol, self.cfg.lot_size,
                            sl, tp1, self.cfg.magic_number,
                            comment=f"SATS_SELL_TQI{last['tqi']:.2f}"
                        )
                        if ok:
                            self._pending_ml_sample = {
                                "features":  features,
                                "direction": -1,
                                "entry":     float(last["entry"]),
                                "sl":        sl,
                                "tp1":       tp1
                            }
                    else:
                        log.warning("⚠️ SL/TP не рассчитаны, пропускаю SELL")

    def _record_trade_result(self, position, result_df: pd.DataFrame):
        """Записывает результат закрытой сделки для ML обучения."""
        if self._pending_ml_sample is None:
            return

        profit = position.profit
        label  = 1 if profit > 0 else 0

        self.ml.add_training_sample(self._pending_ml_sample["features"], label)
        log.info(f"📝 ML обучение: Прибыль={profit:.2f} → Метка={label} | Образцов: {len(self.ml.train_data)}")
        self._pending_ml_sample = None

    def _check_closed_trade_feedback(self, last_row):
        """Дополнительно: проверяем историю MT5 для ML фидбека."""
        # Простая версия — feedback уже обрабатывается в _record_trade_result
        pass


# ══════════════════════════════════════════════════════════════
# 7. БЭКТЕСТ (без MT5, только для проверки логики)
# ══════════════════════════════════════════════════════════════

def backtest_sats(df: pd.DataFrame, cfg: BotConfig) -> dict:
    """
    Быстрый бэктест SATS на историческом DataFrame.
    df должен содержать: open, high, low, close, tick_volume
    """
    core   = SATSCore(cfg)
    result = core.compute(df)
    result["tqi_speed"] = result["tqi"].diff(3).fillna(0)

    ml = MLFilter(cfg)

    trades = []
    active_trade = None

    for i in range(cfg.warmup_bars, len(result)):
        row = result.iloc[i]

        # Обновляем активную сделку
        if active_trade:
            hi = row["high"]
            lo = row["low"]
            d  = active_trade["direction"]

            if d == 1:
                if lo <= active_trade["sl"]:
                    active_trade["result"] = "sl"
                    active_trade["exit_price"] = active_trade["sl"]
                    active_trade["profit_r"]   = -1.0
                elif hi >= active_trade["tp1"] and not active_trade.get("tp1_hit"):
                    active_trade["tp1_hit"] = True
                    log.debug(f"TP1 BUY достигнут на баре {i}")
                elif hi >= active_trade.get("tp3", float("inf")):
                    active_trade["result"] = "tp3"
                    active_trade["exit_price"] = active_trade.get("tp3", hi)
                    active_trade["profit_r"]   = cfg.tp3_r
            elif d == -1:
                if hi >= active_trade["sl"]:
                    active_trade["result"] = "sl"
                    active_trade["exit_price"] = active_trade["sl"]
                    active_trade["profit_r"]   = -1.0
                elif lo <= active_trade["tp1"] and not active_trade.get("tp1_hit"):
                    active_trade["tp1_hit"] = True
                elif lo <= active_trade.get("tp3", 0):
                    active_trade["result"] = "tp3"
                    active_trade["exit_price"] = active_trade.get("tp3", lo)
                    active_trade["profit_r"]   = cfg.tp3_r

            if active_trade.get("result"):
                label = 1 if active_trade["profit_r"] > 0 else 0
                ml.add_training_sample(active_trade["features"], label)
                trades.append(active_trade.copy())
                active_trade = None
                if len(ml.train_data) >= cfg.ml_min_samples:
                    ml.train()

        # Новый сигнал
        if row["flip_up"] and active_trade is None:
            features = ml.extract_features(row)
            allow, proba = ml.predict(features)
            if not cfg.use_ml_filter or allow:
                active_trade = {
                    "bar": i,
                    "direction": 1,
                    "entry": row["entry"],
                    "sl":    row["sl"],
                    "tp1":   row["tp1"],
                    "tp3":   row["tp3"],
                    "features": features,
                    "ml_proba": proba,
                    "result": None,
                    "profit_r": 0.0
                }
        elif row["flip_down"] and active_trade is None:
            features = ml.extract_features(row)
            allow, proba = ml.predict(features)
            if not cfg.use_ml_filter or allow:
                active_trade = {
                    "bar": i,
                    "direction": -1,
                    "entry": row["entry"],
                    "sl":    row["sl"],
                    "tp1":   row["tp1"],
                    "tp3":   row["tp3"],
                    "features": features,
                    "ml_proba": proba,
                    "result": None,
                    "profit_r": 0.0
                }

    # Статистика
    closed = [t for t in trades if t["result"] is not None]
    if not closed:
        return {"error": "Нет закрытых сделок"}

    wins      = [t for t in closed if t["profit_r"] > 0]
    losses    = [t for t in closed if t["profit_r"] <= 0]
    win_rate  = len(wins) / len(closed) if closed else 0
    avg_r     = np.mean([t["profit_r"] for t in closed])
    total_r   = sum(t["profit_r"] for t in closed)

    return {
        "total_trades":  len(closed),
        "win_rate":      f"{win_rate:.1%}",
        "avg_r":         f"{avg_r:+.3f}R",
        "total_r":       f"{total_r:+.2f}R",
        "wins":          len(wins),
        "losses":        len(losses),
        "ml_trained":    ml.is_trained,
        "ml_samples":    len(ml.train_data),
    }


# ══════════════════════════════════════════════════════════════
# 8. ЗАПУСК
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── НАСТРОЙТЕ ЭТИ ПАРАМЕТРЫ ──────────────────────────────
    config = BotConfig(
        mt5_login    = 12345678,          # ← ваш логин MT5
        mt5_password = "your_password",   # ← ваш пароль MT5
        mt5_server   = "ICMarkets-Demo",  # ← ваш сервер

        symbol       = "EURUSD",
        timeframe    = mt5.TIMEFRAME_H1,
        lot_size     = 0.01,
        magic_number = 202501,

        preset       = "Default",        # Scalping / Default / Swing / Crypto 24/7

        # ML настройки
        use_ml_filter  = True,
        ml_min_proba   = 0.60,            # 60% уверенность для входа
        ml_retrain_every = 50,            # переобучать каждые 50 баров
        ml_min_samples   = 100,           # минимум 100 сделок для обучения

        # Risk
        sl_atr_mult  = 1.5,
        tp1_r        = 1.0,
        tp2_r        = 2.0,
        tp3_r        = 3.0,
    )
    # ─────────────────────────────────────────────────────────

    bot = SATSBot(config)
    bot.run()