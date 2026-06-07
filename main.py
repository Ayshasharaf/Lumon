import sys #The sys module gives access to information about the Python runtime environment.


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "web"
    #sys.argv commandline argument => produces [main.py, web] if you run python main.py web
    #sys.argv[0] -> 'main.py'
    #sys.argv[1] -> 'web'
    #if len is 2 then the second argument is the mode, otherwise default to "web"

    if mode == "web":
        import uvicorn #Asynchronous Server Gateway Interface
        #without it FastAPI cannot receive HTTP requests like tomcat apache nginx but for python
        print("Starting LocalLens Web UI...")
        print("Open http://localhost:8000 in your browser")
        #starting the server.
        uvicorn.run(
            "lumon.api.app:app", #tells unicorn where to find the FastAPI application . "lumon.api.app" is the module path, and "app" is the FastAPI instance within that module.
            #it does this internally 
            # from lumon.api.app import app
            host="0.0.0.0", #listen on all network interfaces.
            port=8000,
            reload=False #any changes in code wont automatically restart the server. Set to True during development for convenience.
        )

    else:
        print("Usage:")
        print("  python main.py web   ← start web UI")


if __name__ == "__main__": #automatically sets _name_ to "__main__" when the script is run directly, and to the module name when imported.and runs the function main().
    main()