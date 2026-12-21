# Advisor Trading Strategies — Architecture & Mermaid Diagrams

This document visually describes the trading strategies implemented in `advisor/strategies/`, how they share the fee-aware signal filter (`apply_signal_filters`), and how they connect to `BacktestEngine` and Just2Trade fee schedules.

---

## 1. End-to-End Pipeline Overview

```mermaid
flowchart LR
    subgraph Data["Market Data Sources"]
        YF["Yahoo Finance\n(download_data)"]
        MT5["MetaTrader 5 Server\n(fetch_mt5_historical_data)"]
        CSV["MT4/MT5 CSV Dump\n(load_metatrader_dump)"]
    end

    subgraph Strat["Strategy Layer (advisor/strategies)"]
        REG["StrategyRegistry.get()\n+ optional FEE_AWARE_PRESETS"]
        IND["Causal Indicator Computation\n(rolling / ewm / shift(1))"]
        FLT["apply_signal_filters()\n(min_hold_bars, cooldown_bars)"]
    end

    subgraph Exec["Execution & Backtesting"]
        BT["BacktestEngine\n(bar-by-bar loop)"]
        FEES["FeeSchedule\n(J2T US / EU / FX / Crypto)"]
        MET["BacktestResult\n(Return, Sharpe, DD, Fees)"]
    end

    YF --> REG
    MT5 --> REG
    CSV --> REG
    REG --> IND --> FLT --> BT
    FEES --> BT
    BT --> MET
```

---

## 2. Shared Fee-Aware Signal Filter (`base.py`)

When `min_hold_bars > 0` or `cooldown_bars > 0`, `apply_signal_filters()` enforces a long-only state machine to prevent rapid whipsaw trades under broker minimum/fixed fees. When both are `0`, raw signals pass through unchanged.

```mermaid
stateDiagram-v2
    [*] --> Flat
    Flat --> Long: "raw == Buy AND (i - last_exit_idx) >= cooldown_bars\n[emit Buy, set entry_idx = i]"
    Flat --> Flat: "Buy during cooldown OR Sell/Hold\n[emit Hold]"
    Long --> Flat: "raw == Sell AND (i - entry_idx) >= min_hold_bars\n[emit Sell, set last_exit_idx = i]"
    Long --> Long: "Sell before min_hold_bars OR Buy/Hold\n[emit Hold]"
```

---

## 3. Core Registered Strategies

### 3.1 ATR Trailing Stop (`atr_trailing_stop` — `advisor/strategies/atr.py`)

Volatility-driven breakout entry with a ratcheting ATR trailing stop. Supports `long_only=True` (recommended for long-only backtests so short covers do not emit spurious `Buy` signals).

```mermaid
flowchart TD
    A["Input OHLCV Bar i"] --> B["True Range: max(H-L, |H-PrevClose|, |L-PrevClose|)\nATR = EWM(TR, span=atr_period)"]
    B --> C{"Current Position State?"}

    C -- "Flat" --> D{"cooldown_ok AND trend_ok?\n(Close > TrendEMA if enabled)"}
    D -- "No" --> H1["Emit Hold"]
    D -- "Yes" --> E{"Close - PrevClose >\nATR * atr_multiplier / 2?"}
    E -- "Yes" --> F["Enter LONG\nBuy_Stop = Close - ATR * mult\nEmit Buy"]
    E -- "No" --> G{"not long_only AND\nPrevClose - Close > ATR * mult / 2?"}
    G -- "Yes" --> H["Enter SHORT\nSell_Stop = Close + ATR * mult\nEmit Sell"]
    G -- "No" --> H1

    C -- "Long" --> I["Ratchet Stop Upward:\nBuy_Stop = max(Prev_Buy_Stop, Close - ATR * mult)"]
    I --> J{"Close < Buy_Stop AND\nheld >= min_hold_bars?"}
    J -- "Yes" --> K["Exit LONG\nEmit Sell"]
    J -- "No" --> H2["Emit Hold"]

    C -- "Short" --> L["Ratchet Stop Downward:\nSell_Stop = min(Prev_Sell_Stop, Close + ATR * mult)"]
    L --> M{"Close > Sell_Stop AND\nheld >= min_hold_bars?"}
    M -- "Yes" --> N["Exit SHORT\nEmit Buy"]
    M -- "No" --> H3["Emit Hold"]
```

---

### 3.2 MA-RSI Crossover (`ma_rsi` — `advisor/strategies/ma_rsi.py`)

Dual EMA golden/death crossover gated by Wilder-smoothed RSI (`com = rsi_period - 1`) to avoid exhaustion entries, with optional crossover separation margin and trend EMA filter.

```mermaid
flowchart TD
    A["Input Close Series"] --> B["Short_EMA = EWM(Close, short_ema_period)\nLong_EMA = EWM(Close, long_ema_period)"]
    A --> C["Wilder RSI (com = rsi_period - 1)\nRSI = 100 - 100 / (1 + avg_gain / avg_loss)"]

    B --> D{"Bullish Cross?\nShort_EMA[i-1] < Long_EMA[i-1]\nAND Short_EMA[i] > Long_EMA[i]"}
    C --> D

    D -- "Yes" --> E{"RSI < rsi_overbought\nAND margin >= min_crossover_margin_pct\nAND Close > TrendEMA (if set)?"}
    E -- "Yes" --> F["Raw Signal = Buy"]
    E -- "No" --> H["Raw Signal = Hold"]

    D -- "No" --> G{"Bearish Cross?\nShort_EMA[i-1] > Long_EMA[i-1]\nAND Short_EMA[i] < Long_EMA[i]"}
    G -- "Yes" --> I{"RSI > rsi_oversold\nAND -margin >= min_crossover_margin_pct?"}
    I -- "Yes" --> J["Raw Signal = Sell"]
    I -- "No" --> H
    G -- "No" --> H

    F --> K["apply_signal_filters(min_hold_bars, cooldown_bars)"]
    J --> K
    H --> K
    K --> L["Final Signal"]
```

---

### 3.3 Bollinger Band Squeeze Breakout (`bollinger_squeeze` — `advisor/strategies/bollinger.py`)

Detects non-anticipating volatility compression (all rolling squeeze thresholds shifted by 1 bar to prevent look-ahead bias) and trades breakouts beyond the bands.

```mermaid
flowchart TD
    A["Input Close Series"] --> B["Middle_Band = SMA(Close, window)\nStd_Dev = RollingStd(Close, window)"]
    B --> C["Upper = Middle + num_std_dev * Std_Dev\nLower = Middle - num_std_dev * Std_Dev\nBB_Width = Upper - Lower"]
    C --> D["Squeeze Check (causal shift(1)):\nIs_Squeeze = BB_Width < Min_BB_Width[i-1] + RollingStd[i-1] * squeeze_threshold"]

    D --> E{"Was In Squeeze on Bar i-1?\nIs_Squeeze[i-1] == True"}
    E -- "Yes" --> F{"Close > Upper[i-1] * (1 + buffer)\nAND Close > TrendEMA (if set)?"}
    F -- "Yes" --> G["Raw Signal = Buy"]
    F -- "No" --> H{"Close < Lower[i-1] * (1 - buffer)?"}
    H -- "Yes" --> I["Raw Signal = Sell"]
    H -- "No" --> J["Raw Signal = Hold"]

    E -- "No" --> K{"exit_on_middle_band AND\nClose crossed below Middle_Band?"}
    K -- "Yes" --> I
    K -- "No" --> J

    G --> L["apply_signal_filters(min_hold_bars, cooldown_bars)"]
    I --> L
    J --> L
    L --> M["Final Signal"]
```

---

### 3.4 MACD Histogram Reversal (`macd_histogram_reversal` — `advisor/strategies/macd.py`)

Captures momentum reversals when the MACD Histogram (`MACD - Signal_Line`) flips across zero, optionally requiring `confirm_bars` consecutive bars and minimum relative histogram magnitude (`hist_threshold_pct`).

```mermaid
flowchart TD
    A["Input Close Series"] --> B["EMA_Fast = EWM(Close, fast_period)\nEMA_Slow = EWM(Close, slow_period)\nMACD = EMA_Fast - EMA_Slow"]
    B --> C["Signal_Line = EWM(MACD, signal_period)\nHistogram = MACD - Signal_Line"]

    C --> D{"Bullish Zero-Cross?\nHist[i-n] < 0 AND n consecutive bars >= 0\n(n = confirm_bars)"}
    D -- "Yes" --> E{"|Hist| / Close >= hist_threshold_pct\nAND Close > TrendEMA (if set)?"}
    E -- "Yes" --> F["Raw Signal = Buy"]
    E -- "No" --> H["Raw Signal = Hold"]

    D -- "No" --> G{"Bearish Zero-Cross?\nHist[i-n] > 0 AND n consecutive bars <= 0"}
    G -- "Yes" --> I{"|Hist| / Close >= hist_threshold_pct?"}
    I -- "Yes" --> J["Raw Signal = Sell"]
    I -- "No" --> H
    G -- "No" --> H

    F --> K["apply_signal_filters(min_hold_bars, cooldown_bars)"]
    J --> K
    H --> K
    K --> L["Final Signal"]
```

---

### 3.5 VWAP Crossover (`vwap` / `vwap_cross` — `advisor/strategies/vwap.py`)

Benchmarks price against cumulative (or rolling-window) Volume Weighted Average Price with optional hysteresis bands (`band_pct`) to prevent choppy crossovers around fair value.

```mermaid
flowchart TD
    A["Input High, Low, Close, Volume"] --> B["Typical Price: TP = (H + L + C) / 3\nTP_Volume = TP * Volume"]
    B --> C{"rolling_window > 0?"}
    C -- "Yes" --> D["VWAP = RollingSum(TP_Volume, W) / RollingSum(Volume, W)"]
    C -- "No" --> E["VWAP = CumSum(TP_Volume) / CumSum(Volume)"]

    D --> F["Upper_VWAP = VWAP * (1 + band_pct)\nLower_VWAP = VWAP * (1 - band_pct)"]
    E --> F

    F --> G{"Upward Cross?\nClose[i-1] <= Upper_VWAP[i-1]\nAND Close[i] > Upper_VWAP[i]"}
    G -- "Yes" --> H{"Close > TrendEMA (if set)?"}
    H -- "Yes" --> I["Raw Signal = Buy"]
    H -- "No" --> K["Raw Signal = Hold"]

    G -- "No" --> J{"Downward Cross?\nClose[i-1] >= Lower_VWAP[i-1]\nAND Close[i] < Lower_VWAP[i]"}
    J -- "Yes" --> L["Raw Signal = Sell"]
    J -- "No" --> K

    I --> M["apply_signal_filters(min_hold_bars, cooldown_bars)"]
    L --> M
    K --> M
    M --> N["Final Signal"]
```

---

### 3.6 Opening Gap Fill (`gap_fill` — `advisor/strategies/gap_fill.py`)

*Standalone trade-setup analyzer (not registered in `StrategyRegistry` / `BacktestEngine`).*

```mermaid
flowchart TD
    A["Input OHLCV (>= 2 bars)"] --> B["gap_pct = (Today_Open - Prev_Close) / Prev_Close"]
    B --> C{"gap_pct < threshold_pct?\n(default -0.5%)"}
    C -- "No" --> Z["Return: No trade criteria met."]
    C -- "Yes" --> D["Opening Range:\nor_high = High[-1], or_low = Low[-1]"]
    D --> E{"current_price > or_high?"}
    E -- "No" --> Z
    E -- "Yes" --> F["Return BUY Setup:\nEntry = current_price\nTarget = Prev_Close (gap fill)\nStop = or_low\nR:R = (Target - Entry) / (Entry - Stop)"]
```

---

## 4. Default vs. Fee-Aware Presets (`advisor/strategies/presets.py`)

| Strategy | Default Parameters | Fee-Aware (`daily`) | Fee-Aware (`intraday`) |
|---|---|---|---|
| `atr_trailing_stop` | `period=14, mult=2.0, long_only=False` | `mult=3.0, hold=10, cool=5, ema=50, long_only=True` | `mult=3.5, hold=25, cool=15, ema=100, long_only=True` |
| `ma_rsi` | `12/26 EMA, RSI 14 (30/70)` | `15/40 EMA, hold=10, cool=5, ema=50, margin=0.2%` | `20/60 EMA, hold=25, cool=15, ema=120, margin=0.2%` |
| `bollinger_squeeze` | `win=20, std=2.0, sq_win=100, thr=0.2` | `sq_win=60, thr=0.35, hold=10, cool=5, ema=50, buf=0.3%, mid_exit` | `sq_win=80, thr=0.35, hold=25, cool=15, ema=100, buf=0.3%, mid_exit` |
| `macd_histogram_reversal` | `12/26/9, confirm=1` | `12/26/9, confirm=2, hold=10, cool=5, ema=50, thr=0.1%` | `16/36/12, confirm=3, hold=25, cool=15, ema=120, thr=0.1%` |
| `vwap` / `vwap_cross` | Cumulative VWAP, `band=0%` | `rolling=20, band=1.5%, hold=10, cool=5, ema=50` | `rolling=40, band=1.5%, hold=25, cool=15, ema=100` |

> **Note:** When `fee_profile="j2t_eu_stocks"` (€30/side fixed fee), `get_fee_aware_params()` automatically doubles both `min_hold_bars` and `cooldown_bars`.
