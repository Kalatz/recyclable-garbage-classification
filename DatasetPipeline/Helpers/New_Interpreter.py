import csv
import re
import pandas as pd

class Interpreter:
    """Parse and reconstruct encoded dataset filenames and attribute mappings."""

    def __init__(self):
        """Initialize material, hue, and binary code lookup tables."""
        # ===== MATERIAL =====
        self.MATERIAL_MAPPING = {
            "01": "Polyethylene Terephthalate (PET)",
            "02": "High Density Polyethylene (HDPE)",
            "03": "Polyvinyl Chloride (PVC)",
            "04": "Low Density Polyethylene (LDPE)",
            "05": "Polypropylene (PP)",
            "06": "Polystyrene (PS)",
            "07": "Other Plastic (Other)",
            "20": "Cardboard (PAP)",
            "21": "Paperboard (PAP)",
            "22": "Paper (PAP)",
            "40": "Steel (FE)",
            "41": "Aluminium (ALU)",
            "70": "Clear Glass (GL)",
            "71": "Green Glass (GL)",
            "72": "Brown Glass (GL)",
            "81": "Paper/Cardboard + Plastic (C/PAP)",
            "84": "Paper/Cardboard + Plastic + Aluminum (C/PAP)",
            "90": "Plastic + Aluminium (C/PE)",
        }

        # ===== HUE =====
        self.COLOR_MAPPING = {
            "00": "Clear",
            "01": "Opaque",
            "02": "White",
            "03": "Gray",
            "04": "Black",
            "10": "Red",
            "11": "Pink",
            "12": "Purple",
            "20": "Green",
            "21": "Light Green",
            "30": "Blue",
            "31": "Light Blue",
            "40": "Yellow",
            "41": "Brown",
            "42": "Orange",
            "99": "Other",
        }

        # ===== YES / NO =====
        self.BINARY_MAPPING = {
            "0": "No-N/a",
            "1": "Yes"
        }

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    def get_key(self, value, mapping):
        """Return the first key in a mapping that matches a given value."""
        for k, v in mapping.items():
            if v == value:
                return k
        return None

    def parse_name(self, name):
        """
        Parses: M01H20T1L0C1D0
        """
        pattern = r"M(?P<M>\d{2})H(?P<H>\d{2})T(?P<T>\d)L(?P<L>\d)C(?P<C>\d)D(?P<D>\d)"
        match = re.search(pattern, name)

        if not match:
            raise ValueError("Invalid filename format")

        return match.groupdict()

    # --------------------------------------------------
    # Human-readable description
    # --------------------------------------------------
    def description(self, name):
        """Decode an encoded filename suffix into human-readable attributes."""
        parts = self.parse_name(name)

        return {
            "Material": self.MATERIAL_MAPPING.get(parts["M"]),
            "Hue": self.COLOR_MAPPING.get(parts["H"]),
            "Top/Cap": self.BINARY_MAPPING.get(parts["T"]),
            "Label": self.BINARY_MAPPING.get(parts["L"]),
            "Contaminates": self.BINARY_MAPPING.get(parts["C"]),
            "Deformation": self.BINARY_MAPPING.get(parts["D"]),
        }

    # --------------------------------------------------
    # Rebuild filename from DataFrame row
    # --------------------------------------------------
    def reverse_from_dataframe_row(self, row, datatype="none"):
        """Build an encoded filename (or suffix) from a labeled dataframe row."""
        material = self.get_key(row["Material"], self.MATERIAL_MAPPING)
        hue = self.get_key(row["Hue"], self.COLOR_MAPPING)
        top = self.get_key(row["Top/Cap"], self.BINARY_MAPPING)
        label = self.get_key(row["Label"], self.BINARY_MAPPING)
        contaminates = self.get_key(row["Contaminates"], self.BINARY_MAPPING)
        deformation = self.get_key(row["Deformation"], self.BINARY_MAPPING)

        base = f"M{material}H{hue}T{top}L{label}C{contaminates}D{deformation}"

        if datatype == "none":
            return base
        if datatype in ["ic", "id"]:
            return f"{row['ID']}{datatype}_{base}.png"
        if datatype == "a":
            return f"{row['ID']}{datatype}_{base}.wav"
        if datatype == "vd":
            return f"{row['ID']}{datatype}_{base}.avi"

        raise ValueError("Invalid datatype")
