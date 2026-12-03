from dataclasses import dataclass, field


@dataclass
class Tax:
    enabled: bool = True
    deduction: float = 2_500_000
    rate: float = .22
    other: dict = field(default_factory=dict)

    def estimate(self, realized):
        if not self.enabled:
            return {}
        return {year: max(0, realized.get(year, 0) + self.other.get(year, 0) - self.deduction) * self.rate
                for year in sorted(realized.keys() | self.other.keys())}
