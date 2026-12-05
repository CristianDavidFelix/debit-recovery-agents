"""Collection actions (debit retries, payment agreements): plan, check, execute.

Pure domain code: no LangChain. The assistant graph, the API and tests all use it.
"""

from debit_recovery.actions.audit import AuditRecord, AuditTrail
from debit_recovery.actions.execution import ActionBlockedError, execute_plan
from debit_recovery.actions.plans import (
    ActionPlan,
    AgreementPlan,
    RetryPlan,
    plan_debit_retry,
    plan_payment_agreement,
)

__all__ = [
    "ActionBlockedError",
    "ActionPlan",
    "AgreementPlan",
    "AuditRecord",
    "AuditTrail",
    "RetryPlan",
    "execute_plan",
    "plan_debit_retry",
    "plan_payment_agreement",
]
