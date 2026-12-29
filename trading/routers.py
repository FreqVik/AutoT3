import math
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from data.db import get_db
from trading.models import Trade
from trading.schemas import (
    CloseAllResponse,
    ResetTradesResponse,
    TradeEngineStart,
    TradeEngineStatus,
    TradeStats,
    TradeStatus,
)
from trading.service import NoPriceError, TradeEngine, TradeNotOpenError, TradesOpenError
from trading.state import engine_status, get_engine, start_engine
from trading.state import engine_status, get_engine, list_portfolios, start_engine
from portfolio.models import Portfolio

router = APIRouter(prefix="/trades", tags=["trades"])


@router.get("/engine", response_model=TradeEngineStatus)
def get_trade_engine_status():
    return engine_status()


@router.post("/engine/start", response_model=TradeEngineStatus)
async def start_trade_engine(payload: TradeEngineStart):
    try:
        engine = await start_engine(payload.portfolio_id)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"running": True, "portfolio_id": engine.portfolio_id}


@router.get("", response_model=list[TradeStatus])
async def list_trades(
    status: Literal["open", "closed", "all"] = "all",
    pair: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
    engine: TradeEngine = Depends(get_engine),
):
    """Selected-portfolio signals/trades, newest first."""
    stmt = select(Trade).where(Trade.portfolio_id == engine.portfolio_id)
    stmt = stmt.order_by(Trade.created_at.desc()).limit(limit)
    if status == "open":
        stmt = stmt.where(Trade.status.is_(True))
    elif status == "closed":
        stmt = stmt.where(Trade.status.is_(False), Trade.result.is_not(None))
    if pair:
        stmt = stmt.where(Trade.pair == pair)
    return await engine.enrich(list(db.scalars(stmt).all()))


@router.get("/open", response_model=list[TradeStatus])
async def open_trades(
    db: Session = Depends(get_db),
    engine: TradeEngine = Depends(get_engine),
):
    """Open trades with a fresh current/mark price, pnl, R and distance to SL/TP."""
    rows = db.scalars(
        select(Trade).where(
            Trade.portfolio_id == engine.portfolio_id, Trade.status.is_(True)
        ).order_by(Trade.opened_at)
    ).all()
    return await engine.enrich(list(rows))


@router.get("/stats", response_model=TradeStats)
def stats(db: Session = Depends(get_db), engine: TradeEngine = Depends(get_engine)):
    closed_filter = (
        Trade.portfolio_id == engine.portfolio_id,
        Trade.status.is_(False),
        Trade.result.is_not(None),
    )
    rows = db.scalars(
        select(Trade)
        .where(*closed_filter)
        .order_by(Trade.closed_at.asc().nulls_last(), Trade.created_at.asc())
    ).all()

    n = len(rows)
    wins = sum(1 for trade in rows if float(trade.pnl or 0) > 0)
    losses = n - wins

    pnls = [float(trade.pnl or 0) for trade in rows]
    rs = [float(trade.r_multiple or 0) for trade in rows]
    win_pnls = [pnl for pnl in pnls if pnl > 0]
    loss_pnls = [pnl for pnl in pnls if pnl < 0]

    gross_profit = sum(win_pnls)
    gross_loss = abs(sum(loss_pnls))
    profit_factor = gross_profit / gross_loss if gross_loss else (gross_profit if gross_profit else 0.0)

    avg_win = sum(win_pnls) / len(win_pnls) if win_pnls else 0.0
    avg_loss = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0.0
    largest_win = max(win_pnls, default=0.0)
    largest_loss = min(loss_pnls, default=0.0)
    payoff_ratio = avg_win / abs(avg_loss) if avg_loss else 0.0

    portfolio = db.get(Portfolio, engine.portfolio_id)
    initial_balance = float(portfolio.initial_balance) if portfolio else 0.0
    wallet_balance = float(portfolio.wallet_balance) if portfolio else initial_balance

    streak = 0
    best_streak = 0
    worst_streak = 0
    equity = initial_balance
    peak = initial_balance
    max_drawdown_pct = 0.0
    for pnl in pnls:
        equity += pnl
        if equity > peak:
            peak = equity
        drawdown_pct = (peak - equity) / peak * 100 if peak else 0.0
        max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)

        if pnl > 0:
            streak = streak + 1 if streak > 0 else 1
            best_streak = max(best_streak, streak)
        else:
            streak = streak - 1 if streak < 0 else -1
            worst_streak = min(worst_streak, streak)

    return_pct = ((wallet_balance - initial_balance) / initial_balance * 100) if initial_balance else 0.0

    cagr_pct = 0.0
    if portfolio and initial_balance > 0:
        ending_balance = wallet_balance
        start = portfolio.created_at
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        days = max((datetime.now(timezone.utc) - start).total_seconds() / 86400, 0)
        if days > 1 and ending_balance > 0:
            cagr_pct = (math.pow(ending_balance / initial_balance, 365 / days) - 1) * 100

    open_n = db.scalar(
        select(func.count()).where(
            Trade.portfolio_id == engine.portfolio_id, Trade.status.is_(True)
        )
    ) or 0

    total_fees = sum(
        float(trade.entry_fee or 0) + float(trade.exit_fee or 0)
        for trade in rows
    )

    return TradeStats(
        open_trades=open_n,
        closed_trades=n,
        wins=wins,
        losses=losses,
        win_rate_pct=round(wins / n * 100, 2) if n else 0.0,
        total_pnl=round(sum(pnls), 8),
        avg_r=round(sum(rs) / n, 4) if n else 0.0,
        total_r=round(sum(rs), 4),
        profit_factor=round(profit_factor, 4),
        expectancy=round(sum(pnls) / n, 8) if n else 0.0,
        expectancy_r=round(sum(rs) / n, 4) if n else 0.0,
        avg_win=round(avg_win, 8),
        avg_loss=round(avg_loss, 8),
        largest_win=round(largest_win, 8),
        largest_loss=round(largest_loss, 8),
        payoff_ratio=round(payoff_ratio, 4),
        return_pct=round(return_pct, 4),
        cagr_pct=round(cagr_pct, 4),
        max_drawdown_pct=round(max_drawdown_pct, 4),
        avg_trade_pct=round((sum(pnls) / n / initial_balance * 100) if n and initial_balance else 0.0, 4),
        best_streak=best_streak,
        worst_streak=worst_streak,
        tp_count=sum(trade.result == "tp" for trade in rows),
        sl_count=sum(trade.result == "sl" for trade in rows),
        mc_count=sum(trade.result == "mc" for trade in rows),
        total_fees=round(total_fees, 8),
    )


@router.post("/close-all", response_model=CloseAllResponse)
async def close_all_trades(
    db: Session = Depends(get_db),
    engine: TradeEngine = Depends(get_engine),
):
    """Manually close every open trade at market (taker fee)."""
    res = await engine.close_all()
    rows = [db.get(Trade, tid) for tid in res["closed"]]
    return CloseAllResponse(closed=await engine.enrich(rows), failed=res["failed"])


@router.post("/{trade_id}/close", response_model=TradeStatus)
async def close_trade(
    trade_id: UUID,
    db: Session = Depends(get_db),
    engine: TradeEngine = Depends(get_engine),
):
    """Manually close one open trade at market (taker fee). Booked as result "mc"."""
    try:
        await engine.close_trade(trade_id)
    except TradeNotOpenError as e:
        raise HTTPException(status_code=409 if e.exists else 404, detail=str(e))
    except NoPriceError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return (await engine.enrich([db.get(Trade, trade_id)]))[0]


@router.get("/{trade_id}", response_model=TradeStatus)
async def get_trade(
    trade_id: UUID,
    db: Session = Depends(get_db),
    engine: TradeEngine = Depends(get_engine),
):
    t = db.get(Trade, trade_id)
    if t is None or t.portfolio_id != engine.portfolio_id:
        raise HTTPException(status_code=404, detail=f"Trade {trade_id} not found")
    return (await engine.enrich([t]))[0]


@router.delete("", response_model=ResetTradesResponse)
async def reset_trades(
    confirm: bool = Query(False, description="Must be true. Deletes this portfolio's trade history."),
    engine: TradeEngine = Depends(get_engine),
):
    """
    Reset the selected portfolio's trades, rejected signals and stats history.
    Does not change the wallet (use POST /portfolios/{id}/reset for that).
    Returns 409 while a trade is open.
    """
    if not confirm:
        raise HTTPException(status_code=400, detail="Pass ?confirm=true to delete this portfolio's trades")
    try:
        return ResetTradesResponse(deleted=await engine.reset_trades())
    except TradesOpenError as e:
        raise HTTPException(status_code=409, detail=str(e))

@router.get("/engine", response_model=TradeEngineStatus)
def get_trade_engine_status():
    status = engine_status()
    if not status["running"]:
        status["portfolios"] = list_portfolios()
    return status

@router.get("/engine", response_model=TradeEngineStatus)
def get_trade_engine_status():
    status = engine_status()
    if not status["running"]:
        status["portfolios"] = list_portfolios()
    return status