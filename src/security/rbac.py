import json
from dataclasses import dataclass
from typing import Literal

Role = Literal["employee", "it_support", "security_admin"]


@dataclass(frozen=True)
class UserContext:
    user_id: str = "system"
    role: Role = "security_admin"
    department: str = "all"


class RBACPolicy:
    """Enforces role-based permissions at both tool and argument levels."""

    def __init__(self) -> None:
        self._role_tools: dict[Role, set[str]] = {
            "employee": {"search_enterprise_knowledge", "answer_enterprise_question", "create_support_ticket"},
            "it_support": {"search_enterprise_knowledge", "answer_enterprise_question", "create_support_ticket"},
            "security_admin": {"search_enterprise_knowledge", "answer_enterprise_question", "create_support_ticket"},
        }

    def authorize(
        self,
        user: UserContext,
        tool_name: str,
        raw_arguments: str,
        *,
        is_mutating: bool = False,
    ) -> tuple[bool, str | None]:
        allowed_tools = self._role_tools.get(user.role, set())
        if tool_name not in allowed_tools:
            if is_mutating and user.role != "security_admin":
                return False, f"Role '{user.role}' is not authorized to invoke mutating tool '{tool_name}'."
            # Unknown/custom read-only tools are allowed unless restricted
            if is_mutating:
                return False, f"Role '{user.role}' is not authorized for '{tool_name}'."

        # Argument-level guardrail: standard employees cannot directly open 'critical' priority incidents
        if tool_name == "create_support_ticket" and user.role == "employee":
            try:
                args = json.loads(raw_arguments or "{}")
            except json.JSONDecodeError:
                return True, None
            priority = str(args.get("priority", "medium")).lower()
            if priority == "critical":
                return (
                    False,
                    "Role 'employee' cannot create 'critical' priority tickets directly; "
                    "submit 'high' priority or escalate to 'it_support'/'security_admin'.",
                )

        return True, None
