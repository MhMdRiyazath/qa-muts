"""Controller: decides when to stop unlearning, without a retrained model. Implemented in MUTS-5."""


class Controller:
    def should_stop(self, step: int, model) -> bool:
        raise NotImplementedError("Implemented in MUTS-5")
