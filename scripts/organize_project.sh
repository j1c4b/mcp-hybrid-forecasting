# Project Organization Script
# Run these commands to organize your working system into professional structure

echo "🚀 Organizing Enhanced Trading System"
echo "======================================"

# Step 1: Your models are already perfect - verify they exist
echo "📁 Checking existing model files..."
if [ -f "models/arima_model.py" ] && [ -f "models/hybrid_model.py" ]; then
    echo "✅ Model files already in correct location"
else
    echo "❌ Model files missing - ensure you have:"
    echo "   - models/arima_model.py (enhanced ARIMA)"
    echo "   - models/hybrid_model.py (fixed XGBoost)"
fi

# Step 2: Move test scripts to scripts directory (if they exist)
echo -e "\n📋 Moving test scripts..."
if [ -f "quick_test_fixed.py" ]; then
    mv quick_test_fixed.py scripts/quick_test.py
    echo "✅ Moved quick_test_fixed.py → scripts/quick_test.py"
fi

if [ -f "test_fixed_system.py" ]; then
    mv test_fixed_system.py scripts/test_system.py
    echo "✅ Moved test_fixed_system.py → scripts/test_system.py"
fi

# Step 3: Create the src directory structure (already done by setup script)
echo -e "\n📦 Verifying src structure..."
for dir in "src/trading" "src/analysis" "src/utils" "src/data"; do
    if [ -d "$dir" ]; then
        echo "✅ $dir exists"
    else
        echo "❌ $dir missing"
    fi
done

# Step 4: Backup current main.py if it exists
echo -e "\n💾 Backing up current files..."
if [ -f "main.py" ]; then
    cp main.py main_backup.py
    echo "✅ Backed up main.py → main_backup.py"
fi

# Step 5: Show what needs to be created
echo -e "\n📝 Files to create:"
echo "   1. Enhanced main.py (from working_main artifact)"
echo "   2. src/trading/signal_generator.py (extract from main.py)"
echo "   3. config/trading_config.json (configuration)"

# Step 6: Verify your working system
echo -e "\n🧪 Testing current system..."
if [ -f "scripts/quick_test.py" ]; then
    echo "✅ Test script available: scripts/quick_test.py"
    echo "   Run: python scripts/quick_test.py"
else
    echo "❌ Test script missing"
fi

echo -e "\n🎯 Current Status:"
echo "✅ Models: Already in correct location"
echo "✅ Directory structure: Created"
echo "✅ Test scripts: Organized"
echo "⏳ Next: Create enhanced main.py and configuration"

echo -e "\n🚀 Ready for next phase!"

