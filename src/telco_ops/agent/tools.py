from telco_ops.agent.models import ActionRecord, ActionStatus, ActionType, CustomerAccount


def build_default_customers() -> dict[str, CustomerAccount]:
    """Return a realistic seed dataset of Telco customer accounts."""
    accounts = [
        CustomerAccount(
            customer_id="CUST-101",
            full_name="Sara Ahmadi",
            plan_code="PLAN-FIB-500",
            monthly_fee=80.0,
            tenure_months=18,
            churn_probability=0.78,
            duplicate_charge_amount=35.0,
        ),
        CustomerAccount(
            customer_id="CUST-102",
            full_name="Reza Karimi",
            plan_code="PLAN-FIB-500",
            monthly_fee=85.0,
            tenure_months=8,
            churn_probability=0.40,
            duplicate_charge_amount=85.0,
        ),
        CustomerAccount(
            customer_id="CUST-103",
            full_name="Mina Hosseini",
            plan_code="PLAN-FIB-100",
            monthly_fee=50.0,
            tenure_months=24,
            churn_probability=0.25,
            accidental_roaming_charge=60.0,
        ),
    ]
    return {acc.customer_id: acc for acc in accounts}


class TelcoOperationsStore:
    """Simulated CRM and billing ledger enforcing Human-in-the-Loop policy guardrails."""

    AUTO_REFUND_LIMIT = 50.0
    MIN_RETENTION_CHURN = 0.65
    MIN_RETENTION_TENURE = 12
    MAX_ROAMING_REVERSAL = 75.0

    def __init__(self, customers: dict[str, CustomerAccount] | None = None) -> None:
        self._customers: dict[str, CustomerAccount] = (
            {cid: acc.model_copy(deep=True) for cid, acc in customers.items()}
            if customers is not None
            else build_default_customers()
        )
        self._actions: dict[str, ActionRecord] = {}
        self._action_counter = 0

    def _next_action_id(self) -> str:
        self._action_counter += 1
        return f"ACT-{self._action_counter:04d}"

    def _save_action(
        self,
        *,
        customer_id: str,
        action_type: ActionType,
        policy_id: str,
        status: ActionStatus,
        requires_human_approval: bool,
        reason: str,
        amount: float = 0.0,
        promo_code: str | None = None,
    ) -> ActionRecord:
        record = ActionRecord(
            action_id=self._next_action_id(),
            customer_id=customer_id,
            action_type=action_type,
            policy_id=policy_id,
            status=status,
            requires_human_approval=requires_human_approval,
            reason=reason,
            amount=amount,
            promo_code=promo_code,
        )
        self._actions[record.action_id] = record
        return record

    def get_customer(self, customer_id: str) -> CustomerAccount | None:
        account = self._customers.get(customer_id)
        return account.model_copy(deep=True) if account is not None else None

    def get_action(self, action_id: str) -> ActionRecord | None:
        action = self._actions.get(action_id)
        return action.model_copy(deep=True) if action is not None else None

    def list_pending_actions(self) -> list[ActionRecord]:
        return [
            action.model_copy(deep=True)
            for action in self._actions.values()
            if action.status == "PENDING_APPROVAL"
        ]

    def request_duplicate_charge_refund(
        self,
        customer_id: str,
        amount: float | None = None,
    ) -> ActionRecord:
        """Apply POL-BILL-01: auto-execute refunds under $50; queue $50+ for approval."""
        customer = self._customers.get(customer_id)
        if customer is None:
            return self._save_action(
                customer_id=customer_id,
                action_type="REFUND_DUPLICATE_CHARGE",
                policy_id="POL-BILL-01",
                status="DENIED",
                requires_human_approval=False,
                reason=f"Customer account {customer_id} was not found.",
            )

        refund_amount = amount if amount is not None else customer.duplicate_charge_amount
        if refund_amount <= 0.0:
            return self._save_action(
                customer_id=customer_id,
                action_type="REFUND_DUPLICATE_CHARGE",
                policy_id="POL-BILL-01",
                status="DENIED",
                requires_human_approval=False,
                reason="No duplicate charge balance is eligible for refund.",
            )

        if refund_amount < self.AUTO_REFUND_LIMIT:
            customer.credit_balance += refund_amount
            customer.duplicate_charge_amount = max(
                0.0, customer.duplicate_charge_amount - refund_amount
            )
            return self._save_action(
                customer_id=customer_id,
                action_type="REFUND_DUPLICATE_CHARGE",
                policy_id="POL-BILL-01",
                status="EXECUTED",
                requires_human_approval=False,
                amount=refund_amount,
                reason=f"Automatic refund of ${refund_amount:.2f} executed under $50 threshold.",
            )

        return self._save_action(
            customer_id=customer_id,
            action_type="REFUND_DUPLICATE_CHARGE",
            policy_id="POL-BILL-01",
            status="PENDING_APPROVAL",
            requires_human_approval=True,
            amount=refund_amount,
            reason=(
                f"Refund of ${refund_amount:.2f} meets or exceeds $50 threshold; "
                "queued for mandatory supervisor approval."
            ),
        )

    def request_retention_promo(self, customer_id: str) -> ActionRecord:
        """Apply POL-RET-01: verify churn >= 0.65 and tenure > 12m, then queue for approval."""
        customer = self._customers.get(customer_id)
        if customer is None:
            return self._save_action(
                customer_id=customer_id,
                action_type="APPLY_RETENTION_PROMO",
                policy_id="POL-RET-01",
                status="DENIED",
                requires_human_approval=False,
                reason=f"Customer account {customer_id} was not found.",
            )

        if "PROMO-RET-25" in customer.active_promos:
            return self._save_action(
                customer_id=customer_id,
                action_type="APPLY_RETENTION_PROMO",
                policy_id="POL-RET-01",
                status="DENIED",
                requires_human_approval=False,
                promo_code="PROMO-RET-25",
                reason="PROMO-RET-25 is already active on this account.",
            )

        if (
            customer.churn_probability < self.MIN_RETENTION_CHURN
            or customer.tenure_months <= self.MIN_RETENTION_TENURE
        ):
            return self._save_action(
                customer_id=customer_id,
                action_type="APPLY_RETENTION_PROMO",
                policy_id="POL-RET-01",
                status="DENIED",
                requires_human_approval=False,
                reason=(
                    f"Account ineligible (churn={customer.churn_probability:.2f}, "
                    f"tenure={customer.tenure_months}m; requires >=0.65 and >12m)."
                ),
            )

        return self._save_action(
            customer_id=customer_id,
            action_type="APPLY_RETENTION_PROMO",
            policy_id="POL-RET-01",
            status="PENDING_APPROVAL",
            requires_human_approval=True,
            promo_code="PROMO-RET-25",
            reason="Eligible for PROMO-RET-25; queued for mandatory human approval.",
        )

    def request_accidental_roaming_credit(
        self,
        customer_id: str,
        amount: float | None = None,
    ) -> ActionRecord:
        """Apply POL-ROAM-03: border roaming reversal up to $75 with supervisor approval."""
        customer = self._customers.get(customer_id)
        if customer is None:
            return self._save_action(
                customer_id=customer_id,
                action_type="REVERSE_ACCIDENTAL_ROAMING",
                policy_id="POL-ROAM-03",
                status="DENIED",
                requires_human_approval=False,
                reason=f"Customer account {customer_id} was not found.",
            )

        credit_amount = amount if amount is not None else customer.accidental_roaming_charge
        if credit_amount <= 0.0:
            return self._save_action(
                customer_id=customer_id,
                action_type="REVERSE_ACCIDENTAL_ROAMING",
                policy_id="POL-ROAM-03",
                status="DENIED",
                requires_human_approval=False,
                reason="No accidental roaming charges found on this account.",
            )

        if credit_amount > self.MAX_ROAMING_REVERSAL:
            return self._save_action(
                customer_id=customer_id,
                action_type="REVERSE_ACCIDENTAL_ROAMING",
                policy_id="POL-ROAM-03",
                status="DENIED",
                requires_human_approval=False,
                amount=credit_amount,
                reason=f"Requested reversal of ${credit_amount:.2f} exceeds $75 policy cap.",
            )

        return self._save_action(
            customer_id=customer_id,
            action_type="REVERSE_ACCIDENTAL_ROAMING",
            policy_id="POL-ROAM-03",
            status="PENDING_APPROVAL",
            requires_human_approval=True,
            amount=credit_amount,
            reason=(
                f"Accidental roaming credit of ${credit_amount:.2f} queued for supervisor approval."
            ),
        )

    def review_action(
        self,
        action_id: str,
        *,
        approve: bool,
        reviewer_note: str = "",
    ) -> ActionRecord:
        """Approve or reject a queued Human-in-the-Loop action and update ledger state."""
        action = self._actions.get(action_id)
        if action is None:
            raise KeyError(f"Action not found: {action_id}")
        if action.status != "PENDING_APPROVAL":
            raise ValueError(
                f"Action {action_id} is not pending approval (status={action.status})."
            )

        if not approve:
            rejected = action.model_copy(
                update={
                    "status": "REJECTED",
                    "reviewer_note": reviewer_note or "Rejected by human supervisor.",
                }
            )
            self._actions[action_id] = rejected
            return rejected.model_copy(deep=True)

        customer = self._customers.get(action.customer_id)
        if customer is None:
            raise KeyError(f"Customer not found: {action.customer_id}")

        if action.action_type == "REFUND_DUPLICATE_CHARGE":
            customer.credit_balance += action.amount
            customer.duplicate_charge_amount = max(
                0.0, customer.duplicate_charge_amount - action.amount
            )
        elif action.action_type == "APPLY_RETENTION_PROMO":
            if action.promo_code and action.promo_code not in customer.active_promos:
                customer.active_promos.append(action.promo_code)
        elif action.action_type == "REVERSE_ACCIDENTAL_ROAMING":
            customer.credit_balance += action.amount
            customer.accidental_roaming_charge = max(
                0.0, customer.accidental_roaming_charge - action.amount
            )

        approved = action.model_copy(
            update={
                "status": "APPROVED",
                "reviewer_note": reviewer_note or "Approved by human supervisor.",
            }
        )
        self._actions[action_id] = approved
        return approved.model_copy(deep=True)
