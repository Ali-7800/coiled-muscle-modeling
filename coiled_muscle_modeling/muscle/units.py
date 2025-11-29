from svt import Unit,SI

class MuscleUnits(Unit.Collection):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def strain_percent():
        return Unit(symbol = Unit.Symbol(["m"],["m"]),
                    dimension = Unit.Dimension(["length"],["length"]),
                    prefix= Unit.Prefix("c"),
                    alternate_symbol = Unit.Symbol(["\%"]),
                    alternate_prefix = Unit.Prefix(""),)
    @staticmethod
    def strain_units():
        return Unit(symbol = Unit.Symbol(["m"],["m"]),
                    dimension = Unit.Dimension(["length"],["length"]),
                    prefix= Unit.Prefix(""),
                    alternate_symbol = Unit.Symbol(["mm/mm"]),
                    alternate_prefix = Unit.Prefix(""),)
    @staticmethod
    def MPa():
        return SI.Pa("M")

    @staticmethod
    def mm():
        return SI.m(prefix="m")
