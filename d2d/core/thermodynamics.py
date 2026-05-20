"""
Core component: 
Thermodynamics

Author: Ettore Bartalucci
Affiliation: EPFL Lausanne

Description:
The core Thermodynamics dataclass allocates all the information
to define thermodynamic properties, such as temperature, pressure ecc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np