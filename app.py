"""Smart College Helpdesk — Flask application factory and routes.

The original auth, roles, models and Jinja templates are preserved. On top of
them this module wires in the agentic pipeline (``agents/`` package):

    student submits -> complaint saved -> agent graph runs in the background
    -> triage / retrieval / draft / reflection / ethics -> routed + notified

Every complaint is persisted *before* the agent runs, so an agent failure can
never lose a student's submission.
"""
from __future__ import annotations

import threading
from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user
from sqlalchemy import or_
from werkzeug.security import check_password_hash, generate_password_hash

import analytics
from agents.graph import run_agent
from agents.tracing import new_run_id, record_agent_run
from config import Config
from extensions import csrf, db, limiter, login_manager
from models import (
    CATEGORIES,
    PRIORITIES,
    STATUS_FLOW,
    STATUS_LABELS,
    AgentRun,
    Complaint,
    Feedback,
    Notification,
    User,
)
from schema import ensure_schema

MAX_COMPLAINT_CHARS = 4000
MIN_COMPLAINT_CHARS = 10

# Departments a complaint can be routed to (kept in sync with the agents).
DEPARTMENTS = CATEGORIES


# --------------------------------------------------------------------- helpers
def _dashboard_endpoint(role: str) -> str:
    """Landing endpoint for a role."""
    return {"student": "dashboard", "staff": "staff_dashboard", "admin": "admin_dashboard"}.get(
        role, "home"
    )


def role_required(*roles: str):
    """Restrict a view to the given roles (login required first)."""

    def decorator(view):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if current_user.role not in roles:
                flash("Access denied.", "error")
                return redirect(url_for(_dashboard_endpoint(current_user.role)))
            return view(*args, **kwargs)

        return wrapped

    return decorator


def _verify_password(user: User, password: str) -> bool:
    """Check a password, supporting legacy plaintext rows.

    Existing users were stored in plaintext; new/updated passwords are hashed.
    A successful legacy login is transparently upgraded to a hash.
    """
    stored = user.password or ""
    if stored.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(stored, password)
    return stored == password


def can_view_complaint(user: User, complaint: Complaint) -> bool:
    """Students see their own; staff see their department; admins see all."""
    if user.is_admin:
        return True
    if user.is_student:
        return complaint.student_id == user.id
    if user.is_staff:
        return complaint.department == user.department or complaint.staff_id == user.id
    return False


def start_analysis(complaint_id: int, content: str, student_id: int) -> None:
    """Run the agent graph for a complaint, in the background when configured.

    The complaint row already exists, so a failure here only flags the complaint
    for human review — it never loses the submission.
    """
    app = current_app._get_current_object()
    if app.config.get("AGENT_ASYNC", True):
        threading.Thread(
            target=_analysis_worker,
            args=(app, complaint_id, content, student_id),
            daemon=True,
            name=f"agent-{complaint_id}",
        ).start()
    else:
        _analysis_worker(app, complaint_id, content, student_id)


def _analysis_worker(app: Flask, complaint_id: int, content: str, student_id: int) -> None:
    """Background worker: push an app context and run the graph."""
    with app.app_context():
        try:
            run_agent(content, student_id=student_id, complaint_id=complaint_id)
        except Exception as exc:  # defensive: the graph should never raise
            app.logger.exception("Agent run failed for complaint %s", complaint_id)
            try:
                record_agent_run(
                    run_id=new_run_id(),
                    complaint_id=complaint_id,
                    trace=[],
                    mode="fallback",
                    status="error",
                    failure_reason=f"{type(exc).__name__}: {exc}"[:200],
                )
                complaint = db.session.get(Complaint, complaint_id)
                if complaint is not None:
                    complaint.mode = "fallback"
                    complaint.needs_review = True
                    db.session.commit()
            except Exception:  # pragma: no cover - last-resort cleanup
                db.session.rollback()


# ----------------------------------------------------------------- app factory
def create_app(config_object: type = Config) -> Flask:
    """Build the Flask app, register extensions, routes and the agent schema."""
    app = Flask(__name__)
    app.config.from_object(config_object)

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "login"
    csrf.init_app(app)
    limiter.init_app(app)
    app.config.setdefault("RATELIMIT_STORAGE_URI", "memory://")

    with app.app_context():
        added = ensure_schema()
        if added:
            app.logger.info("Schema migrated: %s", ", ".join(added))

    _register_routes(app)
    return app


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


def _register_routes(app: Flask) -> None:
    """Attach all routes to ``app`` (kept in one place for readability)."""

    @app.context_processor
    def inject_globals() -> dict:
        """Values every template needs (notification bell, nav state)."""
        unread = 0
        if current_user.is_authenticated:
            unread = Notification.query.filter_by(user_id=current_user.id, is_read=False).count()
        return {
            "unread_notifications": unread,
            "all_categories": CATEGORIES,
            "all_priorities": PRIORITIES,
            "status_flow": STATUS_FLOW,
            "status_labels": STATUS_LABELS,
            "current_year": datetime.now().year,
            "llm_configured": bool(current_app.config.get("LLM_API_KEY")),
        }

    # ----------------------------------------------------------------- landing
    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/healthz")
    def healthz():
        """Lightweight health probe for Render/Railway."""
        return jsonify({"status": "ok", "llm_configured": bool(current_app.config.get("LLM_API_KEY"))})

    # -------------------------------------------------------------------- auth
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            role = (request.form.get("role") or "student").strip()
            department = (request.form.get("department") or "").strip() or None

            if role not in {"student", "staff", "admin"}:
                flash("Please choose a valid role.", "error")
            elif len(username) < 3:
                flash("Username must be at least 3 characters.", "error")
            elif len(password) < 4:
                flash("Password must be at least 4 characters.", "error")
            elif User.query.filter_by(username=username).first():
                flash("That username is already taken.", "error")
            elif role in {"staff", "admin"} and not department:
                flash("Staff accounts need a department.", "error")
            else:
                if role == "student":
                    department = None
                db.session.add(
                    User(
                        username=username,
                        password=generate_password_hash(password),
                        role=role,
                        department=department,
                    )
                )
                db.session.commit()
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
        return render_template("register.html", departments=DEPARTMENTS)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            user = User.query.filter_by(username=username).first()
            if user and _verify_password(user, password):
                if not (user.password or "").startswith(("pbkdf2:", "scrypt:")):
                    user.password = generate_password_hash(password)  # upgrade legacy row
                    db.session.commit()
                login_user(user)
                return redirect(url_for(_dashboard_endpoint(user.role)))
            flash("Incorrect username or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    @login_required
    def logout():
        logout_user()
        return redirect(url_for("login"))

    # ----------------------------------------------------------------- student
    @app.route("/dashboard")
    @role_required("student")
    def dashboard():
        complaints = (
            Complaint.query.filter_by(student_id=current_user.id)
            .order_by(Complaint.created_at.desc())
            .all()
        )
        stats = {
            "total": len(complaints),
            "open": sum(1 for c in complaints if c.status in {"submitted", "ai_review", "assigned"}),
            "in_progress": sum(1 for c in complaints if c.status == "in_progress"),
            "resolved": sum(1 for c in complaints if c.status == "resolved"),
        }
        return render_template("dashboard.html", complaints=complaints, stats=stats)

    @app.route("/submit", methods=["GET", "POST"])
    @role_required("student")
    @limiter.limit(lambda: current_app.config.get("RATELIMIT_COMPLAINT", "20/hour"))
    def submit_complaint():
        if request.method == "POST":
            content = (request.form.get("content") or "").strip()

            if len(content) < MIN_COMPLAINT_CHARS:
                flash(f"Please describe your issue in at least {MIN_COMPLAINT_CHARS} characters.", "error")
            elif len(content) > MAX_COMPLAINT_CHARS:
                flash(f"Please keep your complaint under {MAX_COMPLAINT_CHARS} characters.", "error")
            else:
                complaint = Complaint(
                    student_id=current_user.id,
                    content=content,
                    status="submitted",
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                )
                db.session.add(complaint)
                db.session.commit()  # persisted before the agent runs

                start_analysis(complaint.id, content, current_user.id)
                flash("Complaint submitted. Our AI is analysing it now.", "success")
                return redirect(url_for("view_complaint", cid=complaint.id))
        return render_template("submit_complaint.html", max_chars=MAX_COMPLAINT_CHARS)

    @app.route("/view_complaint/<int:cid>")
    @login_required
    def view_complaint(cid):
        complaint = db.session.get(Complaint, cid)
        if complaint is None or not can_view_complaint(current_user, complaint):
            flash("Access denied.", "error")
            return redirect(url_for(_dashboard_endpoint(current_user.role)))
        runs = (
            AgentRun.query.filter_by(complaint_id=complaint.id)
            .order_by(AgentRun.created_at.desc())
            .all()
        )
        return render_template(
            "complaint_detail.html",
            complaint=complaint,
            runs=runs,
            analyzing=not runs,
        )

    @app.route("/api/complaint/<int:cid>/analysis")
    @login_required
    def api_analysis_status(cid):
        """Polled by the complaint page while the agent is working."""
        complaint = db.session.get(Complaint, cid)
        if complaint is None or not can_view_complaint(current_user, complaint):
            return jsonify({"error": "not found"}), 404
        run = (
            AgentRun.query.filter_by(complaint_id=complaint.id)
            .order_by(AgentRun.created_at.desc())
            .first()
        )
        return jsonify(
            {
                "done": run is not None,
                "status": "done" if run else "analyzing",
                "mode": complaint.mode,
                "category": complaint.category,
                "priority": complaint.priority,
                "confidence": complaint.confidence,
                "sentiment": complaint.sentiment,
                "needs_human": complaint.needs_human,
                "needs_review": complaint.needs_review,
                "status_value": complaint.status,
                "status_label": complaint.status_label,
            }
        )

    # -------------------------------------------------------------------- staff
    @app.route("/staff")
    @role_required("staff", "admin")
    def staff_dashboard():
        department = request.args.get("department") or current_user.department
        priority = request.args.get("priority") or ""
        status = request.args.get("status") or ""

        query = Complaint.query
        if current_user.is_staff:
            query = query.filter_by(department=current_user.department)
        elif department:
            query = query.filter_by(department=department)
        if priority:
            query = query.filter_by(priority=priority)
        if status:
            query = query.filter_by(status=status)

        order = db.case(
            (Complaint.priority == "High", 0), (Complaint.priority == "Medium", 1), else_=2
        )
        complaints = query.order_by(order, Complaint.created_at.desc()).all()

        workload = [
            {"staff": user, "open": Complaint.query.filter(
                Complaint.staff_id == user.id, Complaint.status != "resolved"
            ).count()}
            for user in User.query.filter_by(role="staff", department=current_user.department).all()
        ] if current_user.is_staff else []

        return render_template(
            "staff_dashboard.html",
            complaints=complaints,
            workload=workload,
            departments=DEPARTMENTS,
            filters={"department": department, "priority": priority, "status": status},
        )

    @app.route("/staff/complaint/<int:cid>/status", methods=["POST"])
    @role_required("staff", "admin")
    def update_complaint_status(cid):
        """One-click status update from the staff queue."""
        complaint = db.session.get(Complaint, cid)
        if complaint is None or not can_view_complaint(current_user, complaint):
            flash("Access denied.", "error")
            return redirect(url_for("staff_dashboard"))

        new_status = (request.form.get("status") or "").strip()
        if new_status not in STATUS_FLOW:
            flash("Unknown status.", "error")
            return redirect(request.referrer or url_for("staff_dashboard"))

        complaint.status = new_status
        complaint.staff_id = complaint.staff_id or current_user.id
        complaint.updated_at = datetime.now()
        if new_status == "resolved":
            complaint.resolved_at = datetime.now()
        db.session.commit()

        _notify(
            complaint.student_id,
            f"Your complaint #{complaint.id} is now “{complaint.status_label}”.",
            complaint.id,
            "status",
        )
        flash("Status updated.", "success")
        return redirect(request.referrer or url_for("staff_dashboard"))

    @app.route("/staff/complaint/<int:cid>/reply", methods=["POST"])
    @role_required("staff", "admin")
    def send_reply(cid):
        """Approve (and optionally edit) the AI draft reply and send it."""
        complaint = db.session.get(Complaint, cid)
        if complaint is None or not can_view_complaint(current_user, complaint):
            flash("Access denied.", "error")
            return redirect(url_for("staff_dashboard"))

        if complaint.needs_human and not current_user.is_admin:
            flash("This is an escalated sensitive case — use the human review queue.", "error")
            return redirect(url_for("review_queue"))

        reply = (request.form.get("reply") or "").strip()
        if len(reply) < 5:
            flash("The reply cannot be empty.", "error")
            return redirect(url_for("view_complaint", cid=cid))

        complaint.response = reply
        complaint.human_approved = True
        complaint.staff_id = current_user.id
        complaint.status = "in_progress" if complaint.status in {"submitted", "ai_review", "assigned"} else complaint.status
        complaint.updated_at = datetime.now()
        db.session.commit()

        _notify(
            complaint.student_id,
            f"Staff replied to your complaint #{complaint.id}.",
            complaint.id,
            "reply",
        )
        flash("Reply sent.", "success")
        return redirect(url_for("view_complaint", cid=cid))

    # --------------------------------------------------------- human review
    @app.route("/review")
    @role_required("staff", "admin")
    def review_queue():
        query = Complaint.query.filter(
            or_(Complaint.needs_human.is_(True), Complaint.needs_review.is_(True))
        )
        if current_user.is_staff:
            query = query.filter_by(department=current_user.department)
        queue = query.order_by(Complaint.created_at.desc()).all()
        return render_template("review_queue.html", queue=queue)

    @app.route("/review/<int:cid>/decision", methods=["POST"])
    @role_required("staff", "admin")
    def review_decision(cid):
        """Approve / edit / reject an escalated or fallback-mode complaint."""
        complaint = db.session.get(Complaint, cid)
        if complaint is None or not can_view_complaint(current_user, complaint):
            flash("Access denied.", "error")
            return redirect(url_for("review_queue"))

        decision = (request.form.get("decision") or "").strip()
        edited = (request.form.get("reply") or "").strip()

        if decision == "approve":
            complaint.human_approved = True
            complaint.needs_human = False
            complaint.needs_review = False
            complaint.response = edited or complaint.draft_reply
            complaint.staff_id = current_user.id
            complaint.status = "assigned"
            message = "A human reviewer approved the handling of your complaint"
        elif decision == "edit":
            if len(edited) < 5:
                flash("Please write the corrected reply.", "error")
                return redirect(url_for("review_queue"))
            complaint.human_approved = True
            complaint.needs_human = False
            complaint.needs_review = False
            complaint.response = edited
            complaint.staff_id = current_user.id
            complaint.status = "assigned"
            message = "A human reviewer wrote a personal reply to your complaint"
        elif decision == "reject":
            complaint.needs_human = False
            complaint.needs_review = True
            complaint.draft_reply = ""
            complaint.staff_id = None
            complaint.status = "submitted"
            message = "Your complaint needs more information from our team"
        else:
            flash("Unknown decision.", "error")
            return redirect(url_for("review_queue"))

        complaint.updated_at = datetime.now()
        db.session.commit()
        _notify(complaint.student_id, f"{message} (#{complaint.id}).", complaint.id, "review")
        flash(f"Complaint #{complaint.id}: {decision}d.", "success")
        return redirect(url_for("review_queue"))

    # -------------------------------------------------------------------- admin
    @app.route("/admin")
    @role_required("admin")
    def admin_dashboard():
        return render_template(
            "admin_dashboard.html",
            kpis=analytics.kpis(),
            category_counts=analytics.category_counts(),
            priority_counts=analytics.priority_counts(),
            status_counts=analytics.status_counts(),
            trend=analytics.trend(),
            rating_distribution=analytics.rating_distribution(),
            agent_table=analytics.agent_performance(),
            evaluation=analytics.evaluation_summary(),
        )

    @app.route("/admin/users")
    @role_required("admin")
    def admin_users():
        users = User.query.order_by(User.role, User.department, User.username).all()
        return render_template("admin_users.html", users=users, departments=DEPARTMENTS)

    @app.route("/admin/users", methods=["POST"])
    @role_required("admin")
    def admin_create_user():
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        role = (request.form.get("role") or "staff").strip()
        department = (request.form.get("department") or "").strip() or None

        if len(username) < 3 or len(password) < 4:
            flash("Username (3+) and password (4+) are required.", "error")
        elif role not in {"student", "staff", "admin"}:
            flash("Unknown role.", "error")
        elif User.query.filter_by(username=username).first():
            flash("Username already exists.", "error")
        else:
            db.session.add(
                User(
                    username=username,
                    password=generate_password_hash(password),
                    role=role,
                    department=None if role == "student" else department,
                )
            )
            db.session.commit()
            flash(f"{role.title()} “{username}” created.", "success")
        return redirect(url_for("admin_users"))

    # ------------------------------------------------------------ notifications
    @app.route("/api/notifications")
    @login_required
    def api_notifications():
        items = (
            Notification.query.filter_by(user_id=current_user.id)
            .order_by(Notification.created_at.desc())
            .limit(15)
            .all()
        )
        return jsonify(
            {
                "unread": sum(1 for item in items if not item.is_read),
                "items": [
                    {
                        "id": item.id,
                        "message": item.message,
                        "type": item.type,
                        "is_read": item.is_read,
                        "complaint_id": item.complaint_id,
                        "created_at": item.created_at.strftime("%d %b %H:%M") if item.created_at else "",
                    }
                    for item in items
                ],
            }
        )

    @app.route("/api/notifications/read", methods=["POST"])
    @login_required
    def api_notifications_read():
        Notification.query.filter_by(user_id=current_user.id, is_read=False).update({"is_read": True})
        db.session.commit()
        return jsonify({"ok": True})

    # ----------------------------------------------------------------- feedback
    @app.route("/feedback/<int:complaint_id>", methods=["GET", "POST"])
    @role_required("student")
    def leave_feedback(complaint_id):
        complaint = db.session.get(Complaint, complaint_id)
        if complaint is None or complaint.student_id != current_user.id:
            flash("Access denied.", "error")
            return redirect(url_for("dashboard"))
        if complaint.status != "resolved":
            flash("You can only leave feedback for resolved complaints.", "error")
            return redirect(url_for("dashboard"))
        if complaint.feedback:
            flash("You have already submitted feedback for this complaint.", "info")
            return redirect(url_for("view_complaint", cid=complaint_id))

        if request.method == "POST":
            try:
                rating = int(request.form.get("rating") or 0)
            except ValueError:
                rating = 0
            if not 1 <= rating <= 5:
                flash("Please choose a rating between 1 and 5 stars.", "error")
            else:
                db.session.add(
                    Feedback(
                        complaint_id=complaint_id,
                        student_id=current_user.id,
                        rating=rating,
                        comments=(request.form.get("comments") or "").strip(),
                        created_at=datetime.now(),
                    )
                )
                db.session.commit()
                flash("Feedback submitted. Thank you!", "success")
                return redirect(url_for("dashboard"))
        return render_template("feedback.html", complaint=complaint)


def _notify(user_id: int | None, message: str, complaint_id: int | None = None, kind: str = "info") -> None:
    """Create an in-app notification (best-effort; never breaks the request)."""
    if not user_id:
        return
    try:
        db.session.add(
            Notification(user_id=user_id, complaint_id=complaint_id, message=message, type=kind)
        )
        db.session.commit()
    except Exception:  # pragma: no cover
        db.session.rollback()


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
