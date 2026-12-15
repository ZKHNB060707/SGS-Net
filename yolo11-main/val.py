"""SGS-Net val entry point. See the root README for examples."""
import sys

if __name__ == "__main__":
    from run import main
    sys.argv.insert(1, "val")
    main()
