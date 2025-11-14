# -*- coding: utf-8 -*-
"""
Created on Wed Jan 10 11:11:27 2024

@author: Shinya-XPS310
"""

import PartClassification as pc
import pandas as pd

data = pc.part_classification(100, 200)
df_soma = data.df_soma
result  = data.df_result
ind_result = data.ind_result

