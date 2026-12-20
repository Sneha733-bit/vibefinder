"""User feedback API routes and protected admin feedback dashboard."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse

from app.config import Settings, get_settings
from app.services.feedback_service import (
    FeedbackAdminSummary,
    FeedbackCreateRequest,
    FeedbackCreateResponse,
    FeedbackRepository,
)

router = APIRouter(tags=["feedback"])


def _get_feedback_repo(request: Request) -> FeedbackRepository:
    repo = getattr(request.app.state, "feedback_repo", None)
    if repo is None:
        settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
        db_path = Path(getattr(request.app.state, "feedback_db_path", settings.FEEDBACK_DB_PATH))
        repo = FeedbackRepository(db_path=db_path)
        request.app.state.feedback_repo = repo
    return repo


def _verify_admin_token(
    request: Request,
    x_admin_key: Optional[str],
    authorization: Optional[str],
) -> None:
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    expected = settings.FEEDBACK_ADMIN_KEY.get_secret_value().strip()
    candidate = (x_admin_key or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
    if not expected or not candidate or not secrets.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin credentials.",
        )


@router.post("/api/feedback", response_model=FeedbackCreateResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackCreateRequest,
    request: Request,
) -> FeedbackCreateResponse:
    """Validate and persistently store user feedback in SQLite."""
    try:
        repo = _get_feedback_repo(request)
        return repo.save_feedback(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save feedback right now. Please try again later.",
        ) from exc


@router.get("/api/feedback/admin/summary", response_model=FeedbackAdminSummary)
async def get_feedback_admin_summary(
    request: Request,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> FeedbackAdminSummary:
    """Return aggregated feedback metrics and submissions for authenticated project admins."""
    _verify_admin_token(request, x_admin_key, authorization)
    repo = _get_feedback_repo(request)
    return repo.get_admin_summary()


@router.get("/admin/feedback", response_class=HTMLResponse, include_in_schema=False)
async def feedback_admin_dashboard() -> HTMLResponse:
    """Serve the protected VibeFinder Feedback Admin Dashboard."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VibeFinder – Feedback Admin Dashboard</title>
  <link rel="stylesheet" href="/static/styles.css" />
  <style>
    .admin-wrap { max-width: 1120px; margin: 48px auto; padding: 0 20px; }
    .admin-auth-card, .admin-panel { background: var(--card-bg, #302019); border: 1px solid rgba(245,154,50,0.22); border-radius: 18px; padding: 28px; }
    .admin-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin: 22px 0; }
    .admin-stat-box { background: rgba(33,19,15,0.7); border: 1px solid rgba(245,154,50,0.18); border-radius: 14px; padding: 16px; }
    .admin-stat-val { font-size: 1.75rem; font-weight: 700; color: #F59A32; margin-top: 4px; }
    .admin-table-wrap { overflow-x: auto; margin-top: 18px; }
    table.admin-table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
    table.admin-table th, table.admin-table td { text-align: left; padding: 12px 10px; border-bottom: 1px solid rgba(200,183,168,0.15); }
    table.admin-table th { color: #F59A32; font-weight: 600; }
    .admin-err { color: #ff8a7a; margin-top: 10px; font-size: 0.92rem; }
  </style>
</head>
<body>
  <div class="admin-wrap">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:24px;">
      <div>
        <span class="section-eyebrow">Protected Team Portal</span>
        <h1 style="margin:6px 0 0;">VibeFinder Feedback Dashboard</h1>
      </div>
      <a href="/" class="btn btn-soft btn-sm">← Back to VibeFinder</a>
    </div>

    <div class="admin-auth-card" id="adminAuthCard">
      <h2 style="margin-top:0;">Admin Sign In</h2>
      <p style="color:var(--text-beige); margin-bottom:16px;">Enter the configured admin key (<code>FEEDBACK_ADMIN_KEY</code>) to view feedback analytics and submissions.</p>
      <form id="adminLoginForm" style="display:flex; gap:12px; flex-wrap:wrap;">
        <input type="password" id="adminKeyInput" placeholder="Enter admin key" required
          style="flex:1; min-width:220px; padding:12px 14px; border-radius:10px; border:1px solid rgba(245,154,50,0.3); background:#21130F; color:#F5EBDD;" />
        <button type="submit" class="btn btn-primary">Unlock Dashboard</button>
      </form>
      <div class="admin-err hidden" id="adminAuthErr"></div>
    </div>

    <div class="admin-panel hidden" id="adminDashboard">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
        <h2 style="margin:0;">Feedback Overview</h2>
        <button type="button" class="btn btn-soft btn-sm" id="adminRefreshBtn">Refresh</button>
      </div>
      <div class="admin-stats" id="adminStatsGrid"></div>
      <h3 style="margin-top:24px;">Individual Submissions</h3>
      <div class="admin-table-wrap">
        <table class="admin-table">
          <thead>
            <tr>
              <th>Date &amp; Time (UTC)</th>
              <th>Name</th>
              <th>Overall</th>
              <th>Usability</th>
              <th>Quality</th>
              <th>Most Liked</th>
              <th>Recommend</th>
              <th>Comments</th>
            </tr>
          </thead>
          <tbody id="adminTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const authCard = document.getElementById("adminAuthCard");
    const dash = document.getElementById("adminDashboard");
    const errEl = document.getElementById("adminAuthErr");
    const keyInput = document.getElementById("adminKeyInput");
    let activeKey = "";

    function esc(s) {
      return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    }

    async function loadDashboard(key) {
      errEl.classList.add("hidden");
      const res = await fetch("/api/feedback/admin/summary", {
        headers: { "X-Admin-Key": key }
      });
      if (!res.ok) {
        errEl.textContent = res.status === 401 ? "Invalid admin key. Please try again." : "Failed to load feedback summary.";
        errEl.classList.remove("hidden");
        return;
      }
      const data = await res.json();
      activeKey = key;
      authCard.classList.add("hidden");
      dash.classList.remove("hidden");

      const stats = [
        ["Total Submissions", data.total_submissions],
        ["Avg Overall Rating", data.avg_overall_rating != null ? data.avg_overall_rating + " / 5" : "—"],
        ["Avg Usability", data.avg_usability_rating != null ? data.avg_usability_rating + " / 5" : "—"],
        ["Avg Rec Quality", data.avg_recommendation_rating != null ? data.avg_recommendation_rating + " / 5" : "—"],
        ["Most Liked Feature", data.most_liked_feature || "—"],
        ["Would Recommend", data.recommend_yes_percent != null ? data.recommend_yes_percent + "%" : "—"]
      ];
      document.getElementById("adminStatsGrid").innerHTML = stats.map(([lbl, val]) =>
        `<div class="admin-stat-box"><div style="font-size:0.85rem;color:var(--text-beige);">${esc(lbl)}</div><div class="admin-stat-val">${esc(val)}</div></div>`
      ).join("");

      const tbody = document.getElementById("adminTableBody");
      if (!data.submissions.length) {
        tbody.innerHTML = '<tr><td colspan="8" style="color:var(--text-beige);">No feedback submissions yet.</td></tr>';
        return;
      }
      tbody.innerHTML = data.submissions.map(item => `
        <tr>
          <td>${esc(item.created_at)}</td>
          <td>${esc(item.name || "Anonymous")}</td>
          <td>⭐ ${item.overall_rating}/5</td>
          <td>⭐ ${item.usability_rating}/5</td>
          <td>⭐ ${item.recommendation_rating}/5</td>
          <td>${esc(item.most_liked_feature)}</td>
          <td>${item.would_recommend ? "Yes" : "No"}</td>
          <td>${esc(item.comments || "—")}</td>
        </tr>
      `).join("");
    }

    document.getElementById("adminLoginForm").addEventListener("submit", (e) => {
      e.preventDefault();
      loadDashboard(keyInput.value.trim());
    });
    document.getElementById("adminRefreshBtn").addEventListener("click", () => {
      if (activeKey) loadDashboard(activeKey);
    });
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)
