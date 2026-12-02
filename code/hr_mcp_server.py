"""
hr_mcp_server.py —— 人事管理系统 MCP Server（教学示例）

在 mcp_server_minimal.py 的协议骨架上，加入真实业务必备的五件事：
  1. 工具职责单一（查人 / 搜人 / 查工时 / 录工时 / 改工时 分开）
  2. 参数校验（日期格式、工时范围、SQL 参数化查询防注入）
  3. 敏感信息脱敏（手机号打码）
  4. 写操作二次确认 + 审计日志留痕
  5. 用户认证与授权（token 从 .env 读取，按角色裁剪工具、校验数据范围）

token 传递方式：放在 JSON-RPC 的 params._meta 里，
不进工具参数、不进模型上下文 —— 模型根本看不到 token。

用法：由 hr_agent.py 自动启动，不要手动跑。
"""
import json
import os
import sqlite3
import sys
from datetime import datetime

PROTOCOL_VERSION = "2026-07-28"
SERVER_INFO = {"name": "hr-mcp-server", "version": "1.1.0"}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "hr_demo.db")


# ============================================================
# 第 0 部分：认证配置（从 .env 读，零第三方依赖）
# ============================================================

def find_env_file():
    """从脚本目录向上找 .env，兼容从归档 code/ 子目录运行。"""
    here = BASE_DIR
    for _ in range(3):
        candidate = os.path.join(here, ".env")
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return os.path.join(BASE_DIR, ".env")


def load_dotenv(path):
    """
    极简 .env 解析器：一行一个 KEY=VALUE，# 开头是注释。
    刻意不装 python-dotenv，看清本质只需 10 行代码。
    encoding="utf-8-sig" 兼容 Windows 编辑器常写的 BOM。
    """
    data = {}
    if not os.path.exists(path):
        return data
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    return data


ENV_FILE = find_env_file()
ENV = load_dotenv(ENV_FILE)
try:
    # .env 里 HR_TOKENS 是一段 JSON：token -> {user, role, employee_id}
    TOKEN_USERS = json.loads(ENV.get("HR_TOKENS", "{}"))
except json.JSONDecodeError as exc:
    TOKEN_USERS = {}
    print(f"[警告] HR_TOKENS 不是合法 JSON：{exc}", file=sys.stderr)

ADMIN_ROLES = ("admin", "hr")


class AuthError(Exception):
    """协议层认证失败，对应 JSON-RPC error。"""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def authenticate(params):
    """
    从 params._meta 取 token 并查表。
    失败抛 AuthError，由 handle_request 转成 JSON-RPC error。
    """
    meta = params.get("_meta") or {}
    # 优先用 _meta（我们自己的 Client）；Cursor 等 IDE 走 stdio 时不会塞私有字段，
    # 所以回退到环境变量——由 Cursor 的 env / envFile 注入，凭证同样不进模型上下文。
    token = meta.get("hr.ai/authToken") or os.environ.get("HR_MCP_TOKEN")
    if not token:
        raise AuthError(-32001, "未认证：缺少 _meta['hr.ai/authToken'] 或环境变量 HR_MCP_TOKEN")
    info = TOKEN_USERS.get(token)
    if not info:
        raise AuthError(-32001, "认证失败：token 无效")
    return {
        "user": info.get("user", "未知用户"),
        "role": info.get("role", "employee"),
        "employee_id": info.get("employee_id"),
    }


def visible_tools(ctx):
    """按角色裁剪工具清单：模型从一开始就看不到的工具，就不可能调用。"""
    if ctx["role"] in ADMIN_ROLES:
        return TOOLS
    hidden = {"search_employees", "update_work_hours"}
    return [t for t in TOOLS if t["name"] not in hidden]


def assert_can_view(ctx, employee_id):
    if ctx["role"] not in ADMIN_ROLES and ctx["employee_id"] != employee_id:
        raise PermissionError(f"无权查看其他员工（{employee_id}）的信息")


# ============================================================
# 第 1 部分：演示数据库（真实项目里换成你的 HR 系统 API）
# ============================================================

def init_db():
    """首次运行建表并灌入演示数据。"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            title TEXT,
            phone TEXT,
            status TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS work_hours (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT,
            work_date TEXT,
            hours REAL,
            project TEXT,
            note TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            action TEXT,
            detail TEXT,
            actor TEXT
        )
    """)
    # 旧版本数据库没有 actor 列，做一次轻量迁移（生产环境用正式 migration）
    cols = [row[1] for row in cur.execute("PRAGMA table_info(audit_log)").fetchall()]
    if "actor" not in cols:
        cur.execute("ALTER TABLE audit_log ADD COLUMN actor TEXT")

    cur.execute("SELECT COUNT(*) FROM employees")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO employees VALUES (?,?,?,?,?,?)",
            [
                ("E001", "张伟", "技术部", "后端工程师", "13812345678", "在职"),
                ("E002", "李娜", "技术部", "前端工程师", "13923456789", "在职"),
                ("E003", "王强", "市场部", "市场经理", "13734567890", "在职"),
                ("E004", "赵敏", "技术部", "测试工程师", "13645678901", "休假"),
            ],
        )
        cur.executemany(
            "INSERT INTO work_hours (employee_id, work_date, hours, project, note) "
            "VALUES (?,?,?,?,?)",
            [
                ("E001", "2026-12-01", 8.0, "MCP 项目", "完成协议调研"),
                ("E001", "2026-12-02", 7.5, "MCP 项目", "写 Server"),
                ("E002", "2026-12-01", 8.0, "官网改版", ""),
            ],
        )
        conn.commit()
    conn.close()


def audit(action, detail, ctx=None):
    """所有写操作留痕，记录操作者。真实系统里这是合规要求。"""
    actor = ctx["user"] if ctx else "anonymous"
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO audit_log (ts, action, detail, actor) VALUES (?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), action, detail, actor),
    )
    conn.commit()
    conn.close()


def mask_phone(phone):
    """手机号脱敏：138****5678。"""
    if not phone or len(phone) < 7:
        return phone
    return phone[:3] + "****" + phone[-4:]


# ============================================================
# 第 2 部分：工具函数 —— 读工具无副作用，写工具要确认
# 每个工具都接收 ctx（当前用户上下文），权限判断在 Server 端
# ============================================================

def get_employee(employee_id: str, ctx=None) -> str:
    """按工号查员工详情，手机号脱敏。普通员工只能查自己。"""
    assert_can_view(ctx, employee_id)
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT id,name,department,title,phone,status FROM employees WHERE id=?",
        (employee_id,),  # 参数化查询，防 SQL 注入
    ).fetchone()
    conn.close()
    if not row:
        return f"未找到工号 {employee_id}"
    data = dict(zip(["工号", "姓名", "部门", "职位", "手机号", "状态"], row))
    data["手机号"] = mask_phone(data["手机号"])
    return json.dumps(data, ensure_ascii=False)


def search_employees(department: str = "", name: str = "", status: str = "", ctx=None) -> str:
    """按部门/姓名/状态搜索员工。仅 HR/管理员可见（tools/list 已裁剪）。"""
    if ctx["role"] not in ADMIN_ROLES:
        raise PermissionError("只有 HR 或管理员可以搜索员工列表")
    sql = "SELECT id,name,department,title,status FROM employees WHERE 1=1"
    params = []
    if department:
        sql += " AND department=?"
        params.append(department)
    if name:
        sql += " AND name LIKE ?"
        params.append(f"%{name}%")  # 参数化，别用 f-string 拼进 SQL
    if status:
        sql += " AND status=?"
        params.append(status)
    else:
        sql += " AND status='在职'"
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    if not rows:
        return "没有符合条件的员工"
    lines = ["| 工号 | 姓名 | 部门 | 职位 | 状态 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def get_work_hours(employee_id: str, start_date: str = "", end_date: str = "", ctx=None) -> str:
    """查某人工时。普通员工只能查自己的。"""
    assert_can_view(ctx, employee_id)
    sql = "SELECT work_date,hours,project,note FROM work_hours WHERE employee_id=?"
    params = [employee_id]
    if start_date:
        sql += " AND work_date>=?"
        params.append(start_date)
    if end_date:
        sql += " AND work_date<=?"
        params.append(end_date)
    sql += " ORDER BY work_date"
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    if not rows:
        return f"{employee_id} 在指定区间没有工时记录"
    total = sum(r[1] for r in rows)
    lines = [f"共 {len(rows)} 条，合计 {total} 小时："]
    for d, h, p, n in rows:
        lines.append(f"- {d}｜{h}h｜{p}" + (f"｜{n}" if n else ""))
    return "\n".join(lines)


def submit_work_hours(employee_id: str, work_date: str, hours: float,
                      project: str, note: str = "", confirm: bool = False,
                      ctx=None) -> str:
    """
    录入工时。普通员工只能给自己录；HR/管理员可代录。
    第一次调用必须 confirm=false，返回待确认摘要；
    用户确认后带 confirm=true 再调一次，才真正写入。
    """
    # ① 身份与参数校验
    if ctx["role"] not in ADMIN_ROLES and ctx["employee_id"] != employee_id:
        raise PermissionError(f"无权为其他人（{employee_id}）录入工时")
    try:
        datetime.strptime(work_date, "%Y-%m-%d")
    except ValueError:
        return "错误：日期格式必须是 YYYY-MM-DD"
    try:
        hours = float(hours)
    except (TypeError, ValueError):
        return "错误：工时必须是数字"
    if not (0 < hours <= 24):
        return "错误：工时必须在 0 到 24 之间"
    conn = sqlite3.connect(DB_PATH)
    emp = conn.execute("SELECT name FROM employees WHERE id=?", (employee_id,)).fetchone()
    conn.close()
    if not emp:
        return f"错误：工号 {employee_id} 不存在"

    summary = f"待录入：{emp[0]}（{employee_id}）｜{work_date}｜{hours}h｜{project}"

    # ② 写操作二次确认
    if not confirm:
        return ("⚠️ 这是写操作，尚未执行。\n" + summary +
                "\n请核对后，带 confirm=true 重新调用以确认写入。")
    if confirm != True:
        return "错误：confirm 参数必须是布尔值 true"

    # ③ 真正写入
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO work_hours (employee_id,work_date,hours,project,note) VALUES (?,?,?,?,?)",
        (employee_id, work_date, hours, project, note),
    )
    conn.commit()
    new_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()

    # ④ 审计留痕（记录操作者）
    audit("submit_work_hours", summary, ctx)
    done = summary.replace("待录入：", "已录入：", 1)
    return f"✅ 已录入（记录号 {new_id}）：{done}"


def update_work_hours(record_id: int, hours: float = None, project: str = "",
                      note: str = "", confirm: bool = False, ctx=None) -> str:
    """修改已有工时记录。仅 HR/管理员可用，同样需要二次确认。"""
    if ctx["role"] not in ADMIN_ROLES:
        raise PermissionError("只有 HR 或管理员可以修改已有工时记录")
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT employee_id,work_date,hours,project FROM work_hours WHERE id=?",
        (record_id,),
    ).fetchone()
    if not row:
        conn.close()
        return f"错误：记录号 {record_id} 不存在"
    if hours is None:
        hours = row[2]
    else:
        try:
            hours = float(hours)
        except (TypeError, ValueError):
            conn.close()
            return "错误：工时必须是数字"
        if not (0 < hours <= 24):
            conn.close()
            return "错误：工时必须在 0 到 24 之间"
    new_project = project or row[3]
    conn.close()

    summary = f"待修改记录 {record_id}：工时={hours}h，项目={new_project}"
    if not confirm:
        return "⚠️ 这是写操作，尚未执行。\n" + summary + "\n确认请带 confirm=true 重新调用。"

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE work_hours SET hours=?, project=?, note=? WHERE id=?",
        (hours, new_project, note, record_id),
    )
    conn.commit()
    conn.close()
    audit("update_work_hours", summary, ctx)
    return f"✅ 已修改：{summary}"


# ============================================================
# 第 3 部分：工具清单（description 是写给模型看的说明书）
# ============================================================

TOOLS = [
    {
        "name": "get_employee",
        "description": "按工号查询员工详细信息（姓名、部门、职位、脱敏手机号、状态）。用户问某个人的情况时用。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "string", "description": "工号，如 E001"}
            },
            "required": ["employee_id"],
        },
    },
    {
        "name": "search_employees",
        "description": "按部门、姓名、在职状态搜索员工列表，返回表格。用户问『技术部有哪些人』时用。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "department": {"type": "string", "description": "部门名，如 技术部"},
                "name": {"type": "string", "description": "姓名关键字，支持模糊匹配"},
                "status": {"type": "string", "description": "在职/休假，默认查在职"},
            },
            "required": [],
        },
    },
    {
        "name": "get_work_hours",
        "description": "查询某员工在指定日期区间的工时明细和合计。用户问『某人这个月工时』时用。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "string", "description": "工号"},
                "start_date": {"type": "string", "description": "起始日期 YYYY-MM-DD"},
                "end_date": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
            },
            "required": ["employee_id"],
        },
    },
    {
        "name": "submit_work_hours",
        "description": "录入新工时。这是写操作：必须先以 confirm=false 调用获取摘要，用户确认后再以 confirm=true 调用才会真正写入。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "string", "description": "工号"},
                "work_date": {"type": "string", "description": "工作日期 YYYY-MM-DD"},
                "hours": {"type": "number", "description": "工时数，0 到 24"},
                "project": {"type": "string", "description": "项目名称"},
                "note": {"type": "string", "description": "备注，可选"},
                "confirm": {"type": "boolean", "description": "是否确认写入，默认 false"},
            },
            "required": ["employee_id", "work_date", "hours", "project"],
        },
    },
    {
        "name": "update_work_hours",
        "description": "修改已有工时记录。写操作，同样需要 confirm=false 预览、confirm=true 确认两步。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_id": {"type": "integer", "description": "记录号"},
                "hours": {"type": "number", "description": "新工时数"},
                "project": {"type": "string", "description": "新项目名"},
                "note": {"type": "string", "description": "新备注"},
                "confirm": {"type": "boolean", "description": "是否确认修改，默认 false"},
            },
            "required": ["record_id"],
        },
    },
]

TOOL_FUNCS = {
    "get_employee": get_employee,
    "search_employees": search_employees,
    "get_work_hours": get_work_hours,
    "submit_work_hours": submit_work_hours,
    "update_work_hours": update_work_hours,
}


# ============================================================
# 第 4 部分：JSON-RPC 处理（认证在这一层统一拦截）
# ============================================================

def handle_request(req):
    rid = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    def ok(result):
        result["_meta"] = {"io.modelcontextprotocol/serverInfo": SERVER_INFO}
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def unauthorized(exc):
        return {"jsonrpc": "2.0", "id": rid,
                "error": {"code": exc.code, "message": exc.message}}

    # discover / initialize 都是公开的握手阶段调用，此时还没有身份上下文。
    # initialize 是 2025 版规范的握手方法，Cursor 等 IDE 仍会发——加上它才能被 IDE 识别。
    if method in ("server/discover", "initialize"):
        return ok({
            "resultType": "complete",
            "protocolVersion": PROTOCOL_VERSION,
            "serverInfo": SERVER_INFO,
            "capabilities": {"tools": {"listChanged": False}},
        })

    # 其余所有方法都要认证
    try:
        ctx = authenticate(params)
    except AuthError as exc:
        return unauthorized(exc)

    if method == "tools/list":
        tools = visible_tools(ctx)
        return ok({"resultType": "complete", "tools": tools})

    if method == "tools/call":
        name = params.get("name")
        arguments = dict(params.get("arguments") or {})
        arguments.pop("ctx", None)  # 防止调用方伪造身份上下文
        func = TOOL_FUNCS.get(name)
        visible_names = {t["name"] for t in visible_tools(ctx)}
        if func is None or name not in visible_names:
            return ok({
                "resultType": "complete",
                "isError": True,
                "content": [{"type": "text", "text": f"未知工具或无权使用：{name}"}],
            })
        try:
            text = func(**arguments, ctx=ctx)
            return ok({
                "resultType": "complete",
                "content": [{"type": "text", "text": str(text)}],
            })
        except PermissionError as exc:
            # 越权访问包成 MCP 结果返回，让模型能向用户解释原因
            return ok({
                "resultType": "complete",
                "isError": True,
                "content": [{"type": "text", "text": f"权限不足：{exc}"}],
            })
        except Exception as exc:
            return ok({
                "resultType": "complete",
                "isError": True,
                "content": [{"type": "text", "text": f"工具执行失败：{exc}"}],
            })
    return {
        "jsonrpc": "2.0", "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main():
    init_db()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": "Parse error"}}
        else:
            # JSON-RPC 通知（如 notifications/initialized）没有 id，不需要回复。
            # 如果照样回一行，客户端会把它当成下一条请求的响应，协议就错位了。
            if not isinstance(req, dict) or "id" not in req:
                continue
            resp = handle_request(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
