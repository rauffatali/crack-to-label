import os
from PIL import Image, ImageTk

from collector.api import get_street_view_image, get_last_street_view_error
from collector.utils.geo_utils import geocode_address
from collector.config.config import TEST_IMAGES_DIR


def _safe_after(root, callback, *args) -> bool:
    try:
        if not root.winfo_exists():
            return False
        root.after(0, callback, *args)
        return True
    except Exception:
        return False


def test_view_image(start_coords, country, city, street):
    """Get or validate coordinates for a test view location.

    Returns:
        tuple: (coords, error_message)
    """
    if start_coords:
        return start_coords, None

    if not all([country, city, street]):
        return None, "Please enter country, city and street"

    address = f"{street}, {city}, {country}"
    try:
        coords = geocode_address(address)
    except Exception as e:
        return None, f"Failed to geocode address: {e}"

    if not coords:
        return None, "Could not find coordinates for the given address"

    return coords, None


def run_test_image_collection(lat, lon, heading, pitch, fov, root, test_complete_callback, test_error_callback):
    """Run the test image collection"""
    try:
        if not (-90 <= pitch <= 90):
            _safe_after(root, test_error_callback, "Invalid pitch range (-90 to 90)")
            return
        if not (10 <= fov <= 120):
            _safe_after(root, test_error_callback, "Invalid FOV range (10 to 120)")
            return
        if not (0 <= heading <= 360):
            _safe_after(root, test_error_callback, "Invalid heading range (0 to 360)")
            return

        image_data = get_street_view_image(lat, lon, pitch, fov, heading)
        if image_data:
            os.makedirs(TEST_IMAGES_DIR, exist_ok=True)
            filename = os.path.join(
                TEST_IMAGES_DIR,
                f"test_view_{lat}_{lon}_{heading}.jpg"
            )
            with open(filename, "wb") as file:
                file.write(image_data)
            _safe_after(root, test_complete_callback, filename)
        else:
            err = get_last_street_view_error() or "Failed to retrieve image"
            _safe_after(root, test_error_callback, err)
    except Exception as e:
        _safe_after(root, test_error_callback, str(e))


def refresh_test_image_display(image_label, photo_container):
    """Render cached source image to fit the current image_label size."""
    source = photo_container.get("source_image")
    if source is None:
        return None

    try:
        image_label.update_idletasks()
        max_w = max(120, image_label.winfo_width() - 20)
        max_h = max(120, image_label.winfo_height() - 20)

        preview = source.copy()
        preview.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(preview)
        photo_container["photo"] = photo
        image_label.configure(image=photo)
        return None
    except Exception as e:
        return f"Failed to render image preview: {e}"


def process_test_image(filename, test_button, image_label, delete_button, photo_container):
    """Process and display the test image.

    Returns:
        tuple: (saved_filename_or_none, error_message_or_none)
    """
    # Handle both CTk and tk widgets
    if hasattr(test_button, "configure"):
        test_button.configure(state="normal")
    else:
        test_button["state"] = "normal"

    try:
        with Image.open(filename) as img:
            photo_container["source_image"] = img.copy()

        render_error = refresh_test_image_display(image_label, photo_container)
        if render_error:
            return None, render_error

        if hasattr(delete_button, "configure"):
            delete_button.configure(state="normal")
        else:
            delete_button["state"] = "normal"

        return filename, None

    except Exception as e:
        return None, f"Failed to display image: {e}"


def delete_test_image(current_test_image, image_label, delete_button):
    """Delete the current test image.

    Returns:
        tuple: (success_bool, error_message_or_none)
    """
    if current_test_image and os.path.exists(current_test_image):
        try:
            os.remove(current_test_image)
            image_label.configure(image="")

            if hasattr(delete_button, "configure"):
                delete_button.configure(state="disabled")
            else:
                delete_button["state"] = "disabled"

            return True, None
        except Exception as e:
            return False, f"Failed to delete image: {e}"

    return False, "No test image to delete"

