; Compile from a fresh staging layout. Build inputs come from the reviewed commit.
#ifndef Stage
  #error Pass /DStage=<directory>
#endif
#ifndef Revision
  #error Pass /DRevision=<full commit>
#endif
#ifndef ProductVersion
  #error Pass /DProductVersion=<version>
#endif
#define VersionDir "v-" + Revision
#define ProductId "RecAndCC.Windows.x64"
#if Len(Revision) != 40 || !FileExists(Stage + "\" + VersionDir + "\python.exe")
  #error Missing staged interpreter or invalid revision
#endif
#if !FileExists(Stage + "\" + VersionDir + "\pythonw.exe") || !FileExists(Stage + "\" + VersionDir + "\build-inputs.json")
  #error Missing GUI interpreter or build inventory
#endif
#define Digit 0
#sub CheckDigit
  #if Pos(Copy(Revision, Digit, 1), "0123456789abcdef") == 0
    #error Revision must use lowercase hexadecimal characters
  #endif
#endsub
#for {Digit = 1; Digit <= 40; Digit++} CheckDigit
#define Pointer FileOpen(Stage + "\current.txt")
#if Pointer == 0 || Trim(FileRead(Pointer)) != VersionDir
  #error Staged current.txt does not match the version directory
#endif
#expr FileClose(Pointer)

[Setup]
AppId={#ProductId}
AppName=RecAndCC
AppVersion={#ProductVersion}
DefaultDirName={userpf}\RecAndCC\App
DisableDirPage=yes
UsePreviousAppDir=no
UsePreviousTasks=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.22000
UninstallDisplayIcon={app}\RecAndCC.exe
DefaultGroupName=RecAndCC
DisableProgramGroupPage=yes
ChangesEnvironment=no
CloseApplications=no
RestartApplications=no
AlwaysRestart=no
RestartIfNeededByRun=no
TimeStampsInUTC=yes
Compression=lzma2/fast
SolidCompression=no
#ifdef RCCRelease
  #if RCCRelease != "1"
    #error Release builds require RCCRelease=1
  #endif
; The protected release host supplies this named tool. Never sign the runtime wildcard.
SignTool=RecAndCCRelease
SignedUninstaller=yes
SignToolRetryCount=0
OutputBaseFilename=RecAndCC-{#ProductVersion}-x64-CANDIDATE
#define LauncherFlags "signcheck"
#else
OutputBaseFilename=RecAndCC-{#ProductVersion}-x64-UNSIGNED-TEST-ONLY
#define LauncherFlags ""
#endif

[Tasks]
Name: "startup"; Description: "Launch RecAndCC when I sign in"; Flags: unchecked

[Files]
Source: "{#SourcePath}\check_install.py"; Flags: dontcopy notimestamp
Source: "{#Stage}\{#VersionDir}\*"; DestDir: "{app}\{#VersionDir}"; Flags: recursesubdirs ignoreversion notimestamp
Source: "{#Stage}\RecAndCC.exe"; DestDir: "{app}"; Flags: ignoreversion notimestamp {#LauncherFlags}
Source: "{#Stage}\rcc.exe"; DestDir: "{app}"; Flags: ignoreversion notimestamp {#LauncherFlags}
; Activate a revision only after every file it needs has been copied.
Source: "{#Stage}\current.txt"; DestDir: "{app}"; Flags: ignoreversion notimestamp

[Icons]
Name: "{userprograms}\RecAndCC"; Filename: "{app}\RecAndCC.exe"; Parameters: "run"

[Code]
const
  RunKey = 'Software\Microsoft\Windows\CurrentVersion\Run';
  UninstKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#ProductId}_is1';
var
  CachedSid: String;
  SetupHandle: THandle;

function NewMutex(Attributes: NativeUInt; Owned: Boolean; Name: String): THandle;
  external 'CreateMutexW@kernel32.dll stdcall';
function LookupMutex(Access: Cardinal; Inherit: Boolean; Name: String): THandle;
  external 'OpenMutexW@kernel32.dll stdcall';
function ReadAttributes(Name: String): Cardinal;
  external 'GetFileAttributesW@kernel32.dll stdcall';
function ReleaseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function UserSid(Param: String): String;
var
  Output: TExecOutput;
  Rc, I, J: Integer;
  Line: String;
begin
  if CachedSid = '' then begin
    if not ExecAndCaptureOutput(ExpandConstant('{sys}\whoami.exe'), '/user /fo csv /nh',
      ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, Rc, Output) then
      RaiseException('Could not identify the current Windows account.');
    if (Rc <> 0) or Output.Error or (GetArrayLength(Output.StdOut) <> 1) then
      RaiseException('Could not identify the current Windows account.');
    Line := Output.StdOut[0];
    I := Pos(',"S-1-', Line);
    if (I = 0) or (Line[Length(Line)] <> '"') then RaiseException('Invalid account identifier.');
    Line := Copy(Line, I + 2, Length(Line) - I - 2);
    for J := 3 to Length(Line) do
      if (Pos(Line[J], '0123456789-') = 0) then RaiseException('Invalid account identifier.');
    CachedSid := Line;
  end;
  Result := CachedSid;
end;

function FixedDir: String;
begin
  Result := ExpandConstant('{userpf}\RecAndCC\App');
end;

function StartupCommand: String;
begin
  Result := '"' + ExpandConstant('{app}\RecAndCC.exe') + '" run';
end;

function RuntimeBusy: Boolean;
var H: THandle;
begin
  H := LookupMutex($00100000, False, 'Global\RecAndCC.' + UserSid('') + '.Runtime');
  if H <> 0 then begin ReleaseHandle(H); Result := True; end
  else Result := DLLGetLastError <> 2;
end;

function StartMaintenance: Boolean;
var Problem: String;
begin
  Problem := '';
  if IsAdmin then Problem := 'Use your normal, unelevated Windows account.'
  else begin
    SetupHandle := NewMutex(0, False, 'Global\RecAndCC.' + UserSid('') + '.Setup');
    if (SetupHandle = 0) or (DLLGetLastError = 183) then
      Problem := 'Another setup is active or its lock cannot be opened.'
    else if RuntimeBusy then Problem := 'Quit RecAndCC before continuing.';
  end;
  Result := Problem = '';
  if not Result then SuppressibleMsgBox(Problem, mbError, MB_OK, IDOK);
  { The process holds SetupHandle until exit, including during rollback. }
end;

function InitializeSetup: Boolean;
begin
  Result := StartMaintenance;
end;

function CheckInstallPaths(const Python, Guard: String): String;
var
  Output: TExecOutput;
  Params, OldDir: String;
  Rc: Integer;
begin
  Result := 'Setup could not verify user data paths. Quit RecAndCC and check your configuration.';
  Params := '-I -B "' + Guard + '" "' + ExpandConstant('{app}') + '" "' + FixedDir + '"';
  if RegQueryStringValue(HKCU, UninstKey, 'InstallLocation', OldDir) and
    (CompareText(RemoveBackslashUnlessRoot(OldDir), FixedDir) = 0) then
    Params := Params + ' --registered';
  if ExecAndCaptureOutput(Python, Params, ExtractFileDir(Python), SW_HIDE, ewWaitUntilTerminated,
    Rc, Output) and not Output.Error then begin
    if Rc = 0 then Result := ''
    else if (Rc = 3) and (GetArrayLength(Output.StdOut) = 1) then begin
      if (Output.StdOut[0] = 'The installation directory cannot pass through a link.') or
         (Output.StdOut[0] = 'The installation directory overlaps RecAndCC user data.') or
         (Output.StdOut[0] = 'The folder contains an unknown installation. Move the existing App folder aside before reinstalling.') or
         (Output.StdOut[0] = 'An installed path is a link. Check the installation directory.') or
         (Output.StdOut[0] = 'Configure an absolute recordings folder before running setup.') or
         (Output.StdOut[0] = 'An absolute recordings directory is required for setup.') or
         (Output.StdOut[0] = 'Quit the running RecAndCC tray before continuing.') then
        Result := Output.StdOut[0];
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Staged: String;
begin
  Result := 'Quit RecAndCC and retry setup.';
  if RuntimeBusy then Exit;
  if CompareText(ExpandConstant('{app}'), FixedDir) <> 0 then begin
    Result := 'Use the default per-user installation directory.'; Exit;
  end;
  try
    ExtractTemporaryFiles('{app}\{#VersionDir}\*');
    ExtractTemporaryFile('check_install.py');
    Staged := ExpandConstant('{tmp}') + '\{app}\{#VersionDir}\python.exe';
    Result := CheckInstallPaths(Staged, ExpandConstant('{tmp}\check_install.py'));
  except
    Result := 'Could not unpack the preflight tools. Check free disk space and retry setup.';
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var Value: String;
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('startup') then begin
    if not RegValueExists(HKCU, RunKey, 'RecAndCC') then begin
      if not RegWriteStringValue(HKCU, RunKey, 'RecAndCC', StartupCommand) then
        RaiseException('Could not register launch at login.');
    end else if not (RegQueryStringValue(HKCU, RunKey, 'RecAndCC', Value) and
      (CompareText(Value, StartupCommand) = 0)) then
      SuppressibleMsgBox('The existing login entry was preserved. To switch installations, disable startup in the old one first.', mbInformation, MB_OK, IDOK);
  end;
end;

function SafeTree(Dir: String): Boolean;
var F: TFindRec;
begin
  Result := False;
  if not FindFirst(AddBackslash(Dir) + '*', F) then Exit;
  try
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then begin
        if (F.Attributes and $400) <> 0 then Exit;
        if ((F.Attributes and $10) <> 0) and not SafeTree(AddBackslash(Dir) + F.Name) then Exit;
      end;
    until not FindNext(F);
    Result := True;
  finally FindClose(F); end;
end;

function InitializeUninstall: Boolean;
var P, Parent: String;
begin
  Result := StartMaintenance;
  if not Result then Exit;
  P := ExpandConstant('{app}');
  Result := CompareText(P, FixedDir) = 0;
  while Result do begin
    Result := (ReadAttributes(P) and $400) = 0;
    Parent := ExtractFileDir(P);
    if (Parent = P) or (Length(P) <= 3) then break;
    P := Parent;
  end;
  if Result then Result := SafeTree(FixedDir);
  if not Result then SuppressibleMsgBox('Check the installation folder and remove any directory links before uninstalling.',
    mbError, MB_OK, IDOK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Value: String;
begin
  if (CurUninstallStep = usUninstall) and RegQueryStringValue(HKCU, RunKey, 'RecAndCC', Value)
    and (CompareText(Value, StartupCommand) = 0) then RegDeleteValue(HKCU, RunKey, 'RecAndCC');
end;
