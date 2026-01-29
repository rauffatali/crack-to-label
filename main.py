#!/usr/bin/env python3
"""
Main entry point for the Image Annotation App Using Segmentation Masks.
"""

import sys


def launch_customtkinter():
    """Launch the Modern CustomTkinter interface"""
    try:
        import customtkinter as ctk
        from gui.ctk.annotation_window import SegmentationAnnotator
        
        ctk.set_appearance_mode("Dark")  # Modes: "System" (standard), "Dark", "Light"
        ctk.set_default_color_theme("blue")  # Themes: "blue" (standard), "green", "dark-blue"
        
        root = ctk.CTk()
        app = SegmentationAnnotator(root)
        root.mainloop()
    except ImportError as e:
        print(f"Error launching CustomTkinter interface: {e}")
        print("Make sure customtkinter is installed: pip install customtkinter")
        sys.exit(1)
    except Exception as e:
        print(f"Error launching CustomTkinter interface: {e}")
        sys.exit(1)


if __name__ == "__main__":
    launch_customtkinter() 
