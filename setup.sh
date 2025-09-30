#!/bin/bash

echo "🚀 Starting MCP Hybrid Forecast Server setup..."

# Install Homebrew if missing
#if ! command -v brew &> /dev/null; then
# echo "🍺 Installing Homebrew..."
#  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
#fi

# Install Python and pip if needed
#echo "🐍 Ensuring Python 3 and pip are available..."
#brew install python

# Set up virtual environment
python3 -m venv hybr_fcst_venv
source hybr_fcst_venv/bin/activate

# Install Python packages
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

echo "✅ Setup complete! Run with:"
echo "source hybr_fcst_venv/bin/activate && python main.py"

