# -*- coding: utf-8 -*-
"""
Created on Thu Nov  2 15:26:50 2023

@author: Shinya-XPS310
"""

class animalBaseClass(object):
    def __init__(self, num):
        self.animallegs = num
        
        
dog  = animalBaseClass(4)
print(dog.animallegs)