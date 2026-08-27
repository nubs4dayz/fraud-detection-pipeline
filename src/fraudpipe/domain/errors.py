"""Domain-level errors."""


class InvalidTransactionError(ValueError):
    """Raised when a raw record cannot be turned into a valid Transaction.

    Carries the offending field name so malformed messages can be routed to
    the dead-letter topic with a usable reason.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"invalid transaction: field '{field}': {reason}")
        self.field = field
        self.reason = reason
