"""
Launcher module for the Data Collector from within the main annotation app.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from tkinter import messagebox
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import customtkinter as ctk


def launch_collector(parent_root: "ctk.CTk", dataset_path: str, on_collection_complete: callable = None):
    """
    Launch the Data Collector GUI.
    
    Args:
        parent_root: The parent CTk root window
        dataset_path: Path to the loaded dataset (for saving collected images)
    """
    try:
        # Ensure collector package is importable
        project_root = Path(__file__).parent.parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        
        from dotenv import load_dotenv
        env_path = project_root / ".env"
        load_dotenv(dotenv_path=env_path, override=True)
        
        # Check for API key
        api_key = os.getenv('GOOGLE_MAPS_API_KEY')
        if not api_key:
            from collector import APIKeyWindow
            api_key_window = APIKeyWindow(parent_root)
            api_key = api_key_window.run()
            if not api_key:
                messagebox.showinfo(
                    "Data Collector",
                    "No API key provided. Data collector cancelled.",
                    parent=parent_root
                )
                return  
        os.environ["GOOGLE_MAPS_API_KEY"] = api_key
        
        # Launch collector with dataset path
        from collector import DataCollectorGUI
        collector = DataCollectorGUI(
            parent=parent_root, 
            dataset_path=dataset_path,
            on_close_callback=on_collection_complete
        )
        
    except ImportError as e:
        messagebox.showerror(
            "Import Error",
            f"Failed to import collector modules: {e}\n\n"
            "Make sure all collector dependencies are installed:\n"
            "pip install python-dotenv geopy tkintermapview requests",
            parent=parent_root
        )
    except Exception as e:
        messagebox.showerror(
            "Error",
            f"Failed to launch data collector: {e}",
            parent=parent_root
        )