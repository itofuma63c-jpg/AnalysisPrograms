#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  7 18:10:46 2024

@author: macuser
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import chardet
import tkinter as tk
from tkinter import filedialog
import firing_pattern_classification
import data_quality_analysis

file_path = '/Volumes/My Passport/FS_ASAP/20240822/signal_test/true_F_values.csv'
data = pd.read_csv(file_path, index_col=0)
print(data)