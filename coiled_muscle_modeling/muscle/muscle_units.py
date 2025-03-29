from svt import Unit,SI

muscle_unit_collection = SI()
strain_unit = Unit(symbol = Unit.Symbol(["m"],["m"]),
    dimension = Unit.Dimension(["length"],["length"]),
    prefix= Unit.Prefix("c"),
    alternate_symbol = Unit.Symbol(["%"]),
    alternate_prefix = Unit.Prefix(""),)
MPa = SI.pascal("M")
mm = SI.meter(prefix="m")
