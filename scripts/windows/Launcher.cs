using System;
using System.Diagnostics;
using System.IO;
using System.Security.Principal;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

// Build the same source for the console and Windows subsystems.
internal static class Launcher
{
    private static string ArgumentsAfterProgram(string command)
    {
        // Windows treats argv[0] specially. Preserve every character of the remaining
        // command line so backslashes, empty arguments, and embedded quotes round trip.
        bool quoted = false;
        int offset = 0;
        while (offset < command.Length)
        {
            char c = command[offset];
            if (c == '"') quoted = !quoted;
            if (!quoted && (c == ' ' || c == '\t')) break;
            offset++;
        }
        return command.Substring(offset).TrimStart(' ', '\t');
    }

    private static int Fail(string message)
    {
#if GUI
        MessageBox.Show(message, "RecAndCC", MessageBoxButtons.OK, MessageBoxIcon.Information);
#else
        Console.Error.WriteLine(message);
#endif
        return 1;
    }

    private static int Run(out string message)
    {
        message = null;
        string sid = WindowsIdentity.GetCurrent().User.Value;
        string prefix = @"Global\RecAndCC." + sid + ".";
        // Create first, then check setup. Setup uses the inverse handshake.
        using (Mutex running = new Mutex(false, prefix + "Runtime"))
        {
            Mutex setup;
            if (Mutex.TryOpenExisting(prefix + "Setup", out setup))
            {
                setup.Dispose();
                throw new InvalidOperationException("RecAndCC setup is active. Try again after it closes.");
            }
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string version = File.ReadAllText(Path.Combine(root, "current.txt")).Trim();
            if (!Regex.IsMatch(version, @"\Av-[0-9a-f]{40}\z"))
                throw new InvalidOperationException("The installed version record is invalid. Run the installer to repair it.");
            string runtime = Path.Combine(root, version);
            if ((File.GetAttributes(runtime) & FileAttributes.ReparsePoint) != 0)
                throw new InvalidOperationException("The installed runtime directory is a link. Run setup to repair it.");
            string tail = ArgumentsAfterProgram(Environment.CommandLine);
#if GUI
            string interpreter = "pythonw.exe";
            if (tail.Length == 0) tail = "run";
#else
            string interpreter = "python.exe";
            Console.CancelKeyPress += delegate(object s, ConsoleCancelEventArgs e) { e.Cancel = true; };
#endif
            ProcessStartInfo start = new ProcessStartInfo();
            start.FileName = Path.Combine(runtime, interpreter);
            start.Arguments = "-I -B -X utf8 -m recandcc " + tail;
            start.UseShellExecute = false;
            foreach (string name in new[] { "TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH" })
                start.EnvironmentVariables.Remove(name);
            using (Process process = Process.Start(start))
            {
                process.WaitForExit();
#if GUI
                if (process.ExitCode != 0 && (tail == "run" || tail == "\"run\""))
                    message = "RecAndCC stopped with exit code " + process.ExitCode + ". Check the app log.";
#endif
                return process.ExitCode;
            }
        }
    }

    [STAThread]
    private static int Main()
    {
        try
        {
            string message;
            int code = Run(out message);
            if (message != null) Fail(message);
            return code;
        }
        catch (Exception error)
        {
            return Fail("Could not launch RecAndCC: " + error.Message);
        }
    }
}
