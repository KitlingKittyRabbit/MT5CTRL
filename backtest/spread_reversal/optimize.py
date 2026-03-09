import os
import sys
import itertools
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv
from mt5ctrl import Backtest  # type: ignore

# 允许直接从仓库根目录运行
sys.path.append(os.path.abspath(os.path.join(
    os.path.dirname(__file__), "../../..")))


def _get_env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or value.strip() == "":
        raise ValueError(f"环境变量 {name} 未设置")
    return value


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ["1", "true", "yes", "y", "on"]


def _parse_dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M")


def _parse_list_float(value: str) -> List[float]:
    return [float(v.strip()) for v in value.split(",") if v.strip() != ""]


def _parse_list_int(value: str) -> List[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip() != ""]


def run_optimization():
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

    account = int(_get_env("MT5_ACCOUNT"))
    password = _get_env("MT5_PASSWORD")
    server = _get_env("MT5_SERVER")
    category_a = _get_env("SPREAD_REV_CATEGORY_A")
    category_b = _get_env("SPREAD_REV_CATEGORY_B")

    signal_timeframe = _get_env("BACKTEST_SIGNAL_TIMEFRAME")
    trading_timeframe = _get_env("BACKTEST_TRADING_TIMEFRAME")
    start_time = _parse_dt(_get_env("BACKTEST_OPT_START_TIME"))
    end_time = _parse_dt(_get_env("BACKTEST_OPT_END_TIME"))
    skip_weekend = _parse_bool(_get_env("BACKTEST_SKIP_WEEKEND", "true"))
    atr_period = int(_get_env("SPREAD_REV_ATR_PERIOD", "14"))
    min_atr = float(_get_env("SPREAD_REV_MIN_ATR", "0.0"))
    stop_loss_atr = float(_get_env("SPREAD_REV_STOP_LOSS_ATR", "2.0"))

    principal = float(_get_env("BACKTEST_PRINCIPAL"))
    total_lot = float(_get_env("BACKTEST_TOTAL_LOT"))
    resample_rule = _get_env("BACKTEST_RESAMPLE_RULE", "D")

    trading_cost = {
        category_a: float(_get_env("BACKTEST_TRADING_COST_A")),
        category_b: float(_get_env("BACKTEST_TRADING_COST_B")),
    }
    contract_size = {
        category_a: float(_get_env("BACKTEST_CONTRACT_SIZE_A")),
        category_b: float(_get_env("BACKTEST_CONTRACT_SIZE_B")),
    }

    # 参数网格
    n_days_list = _parse_list_int(_get_env("BACKTEST_OPT_N_DAYS_LIST"))
    rsi_period_list = _parse_list_int(_get_env("BACKTEST_OPT_RSI_PERIOD_LIST"))
    rsi_overbought_list = _parse_list_float(
        _get_env("BACKTEST_OPT_RSI_OVERBOUGHT_LIST"))
    rsi_oversold_list = _parse_list_float(
        _get_env("BACKTEST_OPT_RSI_OVERSOLD_LIST"))
    stop_loss_atr_list = _parse_list_float(_get_env("BACKTEST_OPT_STOP_LOSS_ATR_LIST", "2.0"))

    param_grid = {
        "n_days": n_days_list,
        "rsi_period": rsi_period_list,
        "rsi_overbought": rsi_overbought_list,
        "rsi_oversold": rsi_oversold_list,
        "stop_loss_atr": stop_loss_atr_list,
    }

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    total_runs = len(combinations)

    print(f"总共需要测试 {total_runs} 种参数组合...")

    bt = Backtest(account=account, password=password, server=server)
    results = []

    for i, params in enumerate(combinations, 1):
        # 合理性过滤：超买应大于超卖
        if not (params["rsi_oversold"] < params["rsi_overbought"]):
            continue

        print(f"\n[{i}/{total_runs}] 正在测试参数: {params}")
        try:
            bs_point = bt.genarate_bs_point4spread_reversal(
                category_a=category_a,
                category_b=category_b,
                signal_timeframe=signal_timeframe,  # type: ignore[arg-type]
                n_days=params["n_days"],
                start_time=start_time,
                end_time=end_time,
                rsi_period=params["rsi_period"],
                rsi_overbought=params["rsi_overbought"],
                rsi_oversold=params["rsi_oversold"],
                atr_period=atr_period,
                min_atr=min_atr,
                stop_loss_atr=params["stop_loss_atr"],
                skip_weekend=skip_weekend,
                trading_timeframe=trading_timeframe,  # type: ignore[arg-type]
                adf_threshold=float(_get_env("BACKTEST_ADF_THRESHOLD")),
            )

            res = bt.backtest(
                bs_point=bs_point,
                principal=principal,
                trading_cost=trading_cost,
                total_lot=total_lot,
                contract_size=contract_size,
                resample_rule=resample_rule,
            )

            results.append({
                **params,
                "total_return": res["total_return"],
                "annualized_return": res["annualized_return"],
                "max_drawdown": res["max_drawdown"],
                "sharpe_ratio": res["sharpe_ratio"],
                "win_rate": res["win_rate"],
                "trade_count": len(res["trade_log"]),
            })
        except Exception as exc:  # noqa: BLE001
            print(f"测试失败: {exc}")
            continue

    if not results:
        print("没有产生有效的回测结果。")
        return

    df = pd.DataFrame(results)
    df = df.sort_values(by="sharpe_ratio", ascending=False)

    print("\n=== 优化完成，排名前 5 的参数组合 ===")
    print(df.head(5).to_string(index=False))

    output_file = os.path.join(os.getcwd(), "optimization_results.csv")
    df.to_csv(output_file, index=False)
    print(f"\n完整结果已保存至 {output_file}")


if __name__ == "__main__":
    run_optimization()
