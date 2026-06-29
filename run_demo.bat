@echo off
REM Agentic RAG 演示脚本 (Windows版本)

echo ========================================
echo   Agentic RAG vs 传统RAG 演示
echo ========================================
echo.

REM 检查是否在正确的目录
if not exist "src" (
    echo 错误：请在 langchain_demo 目录下运行此脚本
    pause
    exit /b 1
)

REM 检查向量数据库
if not exist "vector_store" (
    echo 警告：向量数据库不存在，请先运行 python src/2_rag_system.py 构建向量库
    echo.
    set /p build="是否现在构建？(y/n): "
    if /i "%build%"=="y" (
        cd src
        python 2_rag_system.py
        cd ..
    ) else (
        exit /b 1
    )
)

echo.
echo 请选择演示模式：
echo 1. Agentic RAG 完整演示（展示智能决策过程）
echo 2. 传统RAG vs Agentic RAG 对比（推荐给导师展示）
echo 3. 传统RAG 演示（参考对比）
echo 4. 全部运行（依次执行所有演示）
echo.
set /p choice="请输入选项 (1-4): "

if "%choice%"=="1" (
    echo.
    echo ========================================
    echo   运行 Agentic RAG 完整演示
    echo ========================================
    echo.
    cd src
    python 12_agentic_rag.py
    cd ..
) else if "%choice%"=="2" (
    echo.
    echo ========================================
    echo   运行对比演示
    echo ========================================
    echo.
    cd src
    python 13_rag_comparison.py
    cd ..
) else if "%choice%"=="3" (
    echo.
    echo ========================================
    echo   运行传统RAG演示
    echo ========================================
    echo.
    cd src
    python 5_rag_simple.py
    cd ..
) else if "%choice%"=="4" (
    echo.
    echo ========================================
    echo   运行全部演示
    echo ========================================
    echo.

    echo.
    echo [1/3] 传统RAG演示...
    echo ========================================
    cd src
    python 5_rag_simple.py

    echo.
    echo.
    echo [2/3] Agentic RAG演示...
    echo ========================================
    python 12_agentic_rag.py

    echo.
    echo.
    echo [3/3] 对比演示...
    echo ========================================
    python 13_rag_comparison.py
    cd ..
) else (
    echo 无效选项
    pause
    exit /b 1
)

echo.
echo ========================================
echo   演示完成！
echo ========================================
echo.
echo 查看详细文档：AGENTIC_RAG_DEMO.md
echo.
pause
