import numpy as np
import matplotlib.pyplot as plt
from typing import Union
from svt import Measured,MatplotlibFigure,Check,Unit,MiscUnit


class MuscleCurve(Measured.Curve):
        """
        muscle curve class.
        This is for storing experimental and simulated curves for later plotting
        """
        def __init__(
            self,
            x:Measured,
            y:Measured,
            cross_sectional_area:Measured,
            type:str,
            name:str,
            ) -> None:
            super().__init__(x, y)
            Check.validity(type,"Curve type",self.valid_types())
            self.type = type
            self.name = name
            Check.object_class(cross_sectional_area,Measured,"Cross-sectional area")
            self.cross_sectional_area = cross_sectional_area
            self.x_label,self.y_label,self.classification = self.classify_curve(self.x.unit,self.y.unit)
        
        def class_conversion(self,label:str,target_label:str,data:Measured):
            if (label == "Force") and (target_label == "Stress"):
                #divide data by muscle cross sectional area
                data.scale(1/self.cross_sectional_area)
            elif (label == "Stress") and (target_label == "Force"):
                #multiply data by muscle cross sectional area
                data.scale(self.cross_sectional_area)
            self.x_label,self.y_label,self.classification = self.classify_curve(self.x.unit,self.y.unit)

        
        @staticmethod
        def classify_curve(x_axis_unit,y_axis_unit):
            # A MiscUnit, such as °C, has the dimension of its SI counterpart
            x_axis_unit = getattr(x_axis_unit,"SI_unit",x_axis_unit)
            y_axis_unit = getattr(y_axis_unit,"SI_unit",y_axis_unit)
            if (x_axis_unit.dimension == Unit.Dimension([],[])) and (y_axis_unit.dimension == Unit.Dimension(["mass","length"],["time","time"])):
                x_label = "Strain"
                y_label = "Force"
                classification = "Displacement-Force"
            elif (x_axis_unit.dimension == Unit.Dimension([],[])) and (y_axis_unit.dimension == Unit.Dimension(["mass"],["time","time","length"])):
                x_label = "Strain"
                y_label = "Stress"
                classification = "Displacement-Force"
            elif (x_axis_unit.dimension == Unit.Dimension(["temperature"],[])) and (y_axis_unit.dimension == Unit.Dimension([],[])):
                x_label = "Temperature"
                y_label = "Strain"
                classification = "Temperature-Length"
            else:
                raise ValueError("x axis dimensions and y axis dimensions do not make a known curve type, please check units or add new curve type")
            return x_label,y_label,classification
        
        @classmethod
        def from_text(cls,file_path:str,x_unit,y_unit,cross_sectional_area:Measured,type:str,name:str):
            """
            Reads a curve from a text file with two columns, x and y
            """
            data = np.loadtxt(file_path)
            Check.condition(data.ndim == 2 and data.shape[-1] == 2,ValueError,"Data must have two columns")
            return cls(Measured(data[:,0],x_unit),Measured(data[:,1],y_unit),cross_sectional_area,type,name)

        @staticmethod
        def valid_types():
            return ["Simulation","Experiment"]


class MuscleFigure(MatplotlibFigure):
    def __init__(self, x_unit: Union[Unit, MiscUnit], y_unit: Union[Unit, MiscUnit]) -> None:
        self.x_label,self.y_label,self.classification = MuscleCurve.classify_curve(x_unit,y_unit)
        super().__init__(x_unit, y_unit, z_unit=None, title = self.classification)

    def plotCurve(self,curve:MuscleCurve,**kwargs):
        Check.object_class(curve,MuscleCurve,"Curve")
        Check.condition((curve.classification == self.classification)>0,ValueError,"Curve classification is different than Figure's classification")
        #class conversion
        curve.class_conversion(curve.x_label,self.x_label,curve.x)
        curve.class_conversion(curve.y_label,self.y_label,curve.y)
        #unit conversion
        curve.x.match_unit_to(self.x_unit)
        curve.y.match_unit_to(self.y_unit)
        super().plotCurve(curve,
                        curve_label = "{0} ({1})".format(curve.name,curve.type),
                        x_label = self.x_label,
                        y_label = self.y_label,
                        **kwargs)
