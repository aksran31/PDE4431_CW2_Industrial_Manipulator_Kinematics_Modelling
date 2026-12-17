
from src.simulation import create_animation


if __name__ == "__main__":

    print("Starting industrial manipulator simulation...")

    try:
        create_animation()

    except Exception as error:
        print("\nSimulation error:")
        print(error)

        raise
