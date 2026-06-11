import sys
from PIL import Image

def view_image_ascii(image_path, new_width=100):
    try:
        img = Image.open(image_path).convert('L')
    except Exception as e:
        print(f"Error opening image: {e}")
        return

    # Resize image to fit terminal
    width, height = img.size
    aspect_ratio = height / width
    # Terminal characters are about twice as tall as they are wide
    new_height = int(aspect_ratio * new_width * 0.5)
    img = img.resize((new_width, new_height))

    # Map pixels to ASCII characters
    pixels = img.getdata()
    chars = ["@", "#", "S", "%", "?", "*", "+", ";", ":", ",", ".", " "]
    new_pixels = [chars[pixel // 22] for pixel in pixels]
    new_pixels = ''.join(new_pixels)

    # Print image
    pixel_count = len(new_pixels)
    ascii_image = [new_pixels[index:(index + new_width)] for index in range(0, pixel_count, new_width)]
    ascii_image = "\n".join(ascii_image)
    
    print(f"\n--- Viewing: {image_path} ---\n")
    print(ascii_image)
    print("\n------------------------------\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python view_image.py <path_to_image.png>")
    else:
        view_image_ascii(sys.argv[1])
