//! Minimal reader for the pickled dictionaries Cellpose stores in `.npy` files.
//!
//! Only data is reconstructed. Referenced Python classes are kept as names and
//! never executed.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use crate::error::{CellposeError, Result};

/// Nesting beyond this is not produced by Cellpose and would make recursive
/// drops of the value tree unsafe for the stack.
const MAX_DEPTH: usize = 256;

type Parse<T> = std::result::Result<T, String>;

/// A decoded pickle value.
#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Bytes(Rc<[u8]>),
    Tuple(Rc<Vec<Value>>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    /// `module.name` reference.
    Global(Rc<str>),
    /// Result of calling a global, with the state applied afterwards.
    Object(Rc<Object>),
}

#[derive(Debug)]
pub struct Object {
    callable: Rc<str>,
    args: Rc<Vec<Value>>,
    state: RefCell<Option<Value>>,
}

/// A numpy array found inside a pickle, always in C order.
#[derive(Debug)]
pub struct NumpyArray {
    pub shape: Vec<usize>,
    /// Kind and item size, for example `u2`, `f8`, `U5` or `O8`.
    pub dtype: String,
    big_endian: bool,
    data: ArrayData,
}

#[derive(Debug)]
enum ArrayData {
    Raw(Vec<u8>),
    Objects(Vec<Value>),
}

/// Read the object stored by `np.save(path, obj)` with pickling enabled.
pub fn read_object_npy(bytes: &[u8]) -> Result<Value> {
    decode_object_npy(bytes)
        .map_err(|e| CellposeError::Image(format!("could not read pickled .npy: {e}")))
}

fn decode_object_npy(bytes: &[u8]) -> Parse<Value> {
    if bytes.get(..6) != Some(b"\x93NUMPY") {
        return Err("invalid .npy header".into());
    }
    let (start, len) = match bytes.get(6) {
        Some(1) => {
            let raw = bytes.get(8..10).ok_or("truncated .npy header")?;
            (10, usize::from(u16::from_le_bytes([raw[0], raw[1]])))
        }
        Some(2 | 3) => {
            let raw = bytes.get(8..12).ok_or("truncated .npy header")?;
            let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            (12, len as usize)
        }
        _ => return Err("unsupported .npy version".into()),
    };
    let end = start + len;
    let header = bytes.get(start..end).ok_or("truncated .npy header")?;
    if !String::from_utf8_lossy(header).contains("|O") {
        return Err("file does not hold a Python object".into());
    }
    let value = Reader::new(&bytes[end..]).run()?;
    // `np.save` wraps the object in a zero-dimensional object array.
    match value.to_array() {
        Some(array) => match array?.data {
            ArrayData::Objects(mut items) if items.len() == 1 => Ok(items.remove(0)),
            _ => Err("file does not hold a single Python object".into()),
        },
        None => Ok(value),
    }
}

impl Value {
    /// Look up a string key in a dictionary.
    pub fn get(&self, key: &str) -> Option<Value> {
        let Value::Dict(items) = self else {
            return None;
        };
        // Later assignments win, like in Python.
        items
            .borrow()
            .iter()
            .rev()
            .find(|(k, _)| matches!(k, Value::Str(s) if &**s == key))
            .map(|(_, v)| v.clone())
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Value::None)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            Value::Int(v) => Some(*v != 0),
            _ => self.to_f64().map(|v| v != 0.0),
        }
    }

    /// Decode a Python or numpy scalar.
    pub fn to_f64(&self) -> Option<f64> {
        match self {
            Value::Bool(v) => Some(f64::from(u8::from(*v))),
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Object(obj) if obj.callable.ends_with("multiarray.scalar") => {
                let (dtype, big_endian) = parse_dtype(obj.args.first()?)?;
                let Value::Bytes(raw) = obj.args.get(1)? else {
                    return None;
                };
                let values = decode_numbers(&dtype, big_endian, raw).ok()?;
                values.first().copied()
            }
            _ => None,
        }
    }

    /// Decode a string or a `pathlib` path.
    pub fn to_path(&self) -> Option<PathBuf> {
        match self {
            Value::Str(s) => Some(PathBuf::from(&**s)),
            Value::Object(obj)
                if obj.callable.starts_with("pathlib") && obj.callable.ends_with("Path") =>
            {
                obj.args
                    .iter()
                    .map(|part| match part {
                        Value::Str(s) => Some(&**s),
                        _ => None,
                    })
                    .collect::<Option<PathBuf>>()
            }
            _ => None,
        }
    }

    /// Elements of a list, tuple or numpy array of numbers.
    pub fn to_f64_list(&self) -> Option<Vec<f64>> {
        match self {
            Value::List(items) => items.borrow().iter().map(Value::to_f64).collect(),
            Value::Tuple(items) => items.iter().map(Value::to_f64).collect(),
            _ => self.to_array()?.ok()?.to_f64().ok(),
        }
    }

    /// Elements of a list, tuple or numpy array of file names.
    pub fn to_path_list(&self) -> Option<Vec<PathBuf>> {
        match self {
            Value::List(items) => items.borrow().iter().map(Value::to_path).collect(),
            Value::Tuple(items) => items.iter().map(Value::to_path).collect(),
            _ => self.to_array()?.ok()?.to_paths(),
        }
    }

    /// Interpret the value as a numpy array; `None` if it is something else.
    pub fn to_array(&self) -> Option<Parse<NumpyArray>> {
        let Value::Object(obj) = self else {
            return None;
        };
        if obj.callable.ends_with("multiarray._reconstruct") {
            Some(array_from_state(&obj.state.borrow()))
        } else if obj.callable.ends_with("numeric._frombuffer") {
            Some(array_from_buffer(&obj.args))
        } else {
            None
        }
    }
}

impl NumpyArray {
    /// All elements in C order.
    pub fn to_f64(&self) -> Parse<Vec<f64>> {
        match &self.data {
            ArrayData::Raw(raw) => decode_numbers(&self.dtype, self.big_endian, raw),
            ArrayData::Objects(items) => items
                .iter()
                .map(|v| v.to_f64().ok_or_else(|| "expected numbers".to_owned()))
                .collect(),
        }
    }

    fn to_paths(&self) -> Option<Vec<PathBuf>> {
        let raw = match &self.data {
            ArrayData::Objects(items) => return items.iter().map(Value::to_path).collect(),
            ArrayData::Raw(raw) => raw,
        };
        let chars: usize = self.dtype.strip_prefix('U')?.parse().ok()?;
        if chars == 0 {
            return None;
        }
        raw.chunks_exact(chars * 4)
            .map(|item| {
                item.chunks_exact(4)
                    .map(|c| {
                        let c = [c[0], c[1], c[2], c[3]];
                        if self.big_endian {
                            u32::from_be_bytes(c)
                        } else {
                            u32::from_le_bytes(c)
                        }
                    })
                    .take_while(|&c| c != 0)
                    .map(char::from_u32)
                    .collect::<Option<String>>()
                    .map(PathBuf::from)
            })
            .collect()
    }
}

/// Decode `dtype('u2')` plus its state into `("u2", big_endian)`.
fn parse_dtype(value: &Value) -> Option<(String, bool)> {
    let Value::Object(obj) = value else {
        return None;
    };
    if &*obj.callable != "numpy.dtype" {
        return None;
    }
    let Some(Value::Str(name)) = obj.args.first() else {
        return None;
    };
    let big_endian = match &*obj.state.borrow() {
        Some(Value::Tuple(state)) => matches!(state.get(1), Some(Value::Str(s)) if &**s == ">"),
        _ => false,
    };
    Some((name.to_string(), big_endian))
}

fn parse_shape(value: &Value) -> Parse<(Vec<usize>, usize)> {
    let Value::Tuple(dims) = value else {
        return Err("invalid ndarray shape".into());
    };
    let shape = dims
        .iter()
        .map(|dim| match dim {
            Value::Int(v) => usize::try_from(*v).map_err(|_| "negative ndarray dimension".into()),
            _ => Err("invalid ndarray shape".into()),
        })
        .collect::<Parse<Vec<usize>>>()?;
    let len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or("ndarray shape is too large")?;
    Ok((shape, len))
}

fn array_from_state(state: &Option<Value>) -> Parse<NumpyArray> {
    let Some(Value::Tuple(state)) = state else {
        return Err("ndarray has no state".into());
    };
    let [_version, shape, dtype, fortran, data] = state.as_slice() else {
        return Err("unsupported ndarray state".into());
    };
    let fortran = fortran.as_bool().ok_or("invalid ndarray order flag")?;
    let data = match data {
        Value::Bytes(raw) => ArrayData::Raw(raw.to_vec()),
        Value::List(items) => ArrayData::Objects(items.borrow().clone()),
        _ => return Err("missing ndarray data".into()),
    };
    build_array(shape, dtype, fortran, data)
}

fn array_from_buffer(args: &[Value]) -> Parse<NumpyArray> {
    let [Value::Bytes(raw), dtype, shape, Value::Str(order)] = args else {
        return Err("unsupported ndarray buffer".into());
    };
    build_array(shape, dtype, &**order == "F", ArrayData::Raw(raw.to_vec()))
}

fn build_array(shape: &Value, dtype: &Value, fortran: bool, data: ArrayData) -> Parse<NumpyArray> {
    let (shape, len) = parse_shape(shape)?;
    let (dtype, big_endian) = parse_dtype(dtype).ok_or("unsupported ndarray dtype")?;
    let data = match data {
        ArrayData::Raw(raw) => {
            let item = item_size(&dtype)?;
            if len.checked_mul(item) != Some(raw.len()) {
                return Err(format!(
                    "ndarray data length {} does not match shape {shape:?} and dtype {dtype}",
                    raw.len()
                ));
            }
            if fortran {
                let mut out = Vec::with_capacity(raw.len());
                for i in fortran_to_c_order(&shape, len) {
                    out.extend_from_slice(&raw[i * item..(i + 1) * item]);
                }
                ArrayData::Raw(out)
            } else {
                ArrayData::Raw(raw)
            }
        }
        ArrayData::Objects(items) => {
            if items.len() != len {
                return Err("ndarray object count does not match its shape".into());
            }
            if fortran {
                let order = fortran_to_c_order(&shape, len);
                ArrayData::Objects(order.into_iter().map(|i| items[i].clone()).collect())
            } else {
                ArrayData::Objects(items)
            }
        }
    };
    Ok(NumpyArray {
        shape,
        dtype,
        big_endian,
        data,
    })
}

/// Fortran-order position of every element, listed in C order.
fn fortran_to_c_order(shape: &[usize], len: usize) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &dim in shape {
        strides.push(stride);
        stride *= dim;
    }
    let mut index = vec![0usize; shape.len()];
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(index.iter().zip(&strides).map(|(i, s)| i * s).sum());
        for axis in (0..shape.len()).rev() {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    out
}

fn item_size(dtype: &str) -> Parse<usize> {
    let unsupported = || format!("unsupported ndarray dtype {dtype}");
    let mut chars = dtype.chars();
    let kind = chars.next().ok_or_else(unsupported)?;
    let size: usize = chars.as_str().parse().map_err(|_| unsupported())?;
    match kind {
        'U' => size.checked_mul(4).ok_or_else(unsupported),
        'b' | 'u' | 'i' | 'f' if matches!(size, 1 | 2 | 4 | 8) => Ok(size),
        _ => Err(unsupported()),
    }
}

fn decode_numbers(dtype: &str, big_endian: bool, raw: &[u8]) -> Parse<Vec<f64>> {
    macro_rules! decode {
        ($t:ty) => {
            raw.chunks_exact(std::mem::size_of::<$t>())
                .map(|chunk| {
                    let mut item = [0u8; std::mem::size_of::<$t>()];
                    item.copy_from_slice(chunk);
                    if big_endian {
                        item.reverse();
                    }
                    <$t>::from_le_bytes(item) as f64
                })
                .collect()
        };
    }
    Ok(match dtype {
        "b1" | "u1" => decode!(u8),
        "u2" => decode!(u16),
        "u4" => decode!(u32),
        "u8" => decode!(u64),
        "i1" => decode!(i8),
        "i2" => decode!(i16),
        "i4" => decode!(i32),
        "i8" => decode!(i64),
        "f4" => decode!(f32),
        "f8" => decode!(f64),
        _ => return Err(format!("unsupported ndarray dtype {dtype}")),
    })
}

/// A value together with its nesting depth at creation.
type Slot = (Value, usize);

struct Reader<'a> {
    input: &'a [u8],
    pos: usize,
    stack: Vec<Slot>,
    marks: Vec<usize>,
    memo: HashMap<u32, Slot>,
}

impl<'a> Reader<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            pos: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
        }
    }

    fn take(&mut self, len: usize) -> Parse<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or("truncated pickle")?;
        let out = self.input.get(self.pos..end).ok_or("truncated pickle")?;
        self.pos = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Parse<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn byte(&mut self) -> Parse<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn len_u32(&mut self) -> Parse<usize> {
        Ok(u32::from_le_bytes(self.array()?) as usize)
    }

    fn len_u64(&mut self) -> Parse<usize> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| "pickle too large".into())
    }

    fn line(&mut self) -> Parse<&'a str> {
        let rest = &self.input[self.pos..];
        let len = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("truncated pickle")?;
        self.pos += len + 1;
        std::str::from_utf8(&rest[..len]).map_err(|_| "invalid text in pickle".into())
    }

    fn text(&mut self, len: usize) -> Parse<Value> {
        let raw = self.take(len)?;
        // Python writes lone surrogates (undecodable file names) as-is.
        Ok(Value::Str(String::from_utf8_lossy(raw).into()))
    }

    fn bytes(&mut self, len: usize) -> Parse<Value> {
        Ok(Value::Bytes(self.take(len)?.into()))
    }

    fn push(&mut self, value: Value) {
        self.stack.push((value, 0));
    }

    fn push_nested(&mut self, value: Value, depth: usize) -> Parse<()> {
        if depth >= MAX_DEPTH {
            return Err("pickle is nested too deeply".into());
        }
        self.stack.push((value, depth + 1));
        Ok(())
    }

    fn pop(&mut self) -> Parse<Slot> {
        if self.marks.last().is_some_and(|&m| m >= self.stack.len()) {
            return Err("invalid pickle stack".into());
        }
        self.stack
            .pop()
            .ok_or_else(|| "invalid pickle stack".into())
    }

    /// Pop `count` values, returning them with their greatest depth.
    fn pop_n(&mut self, count: usize) -> Parse<(Vec<Value>, usize)> {
        let mut out = Vec::with_capacity(count);
        let mut depth = 0;
        for _ in 0..count {
            let (value, d) = self.pop()?;
            depth = depth.max(d);
            out.push(value);
        }
        out.reverse();
        Ok((out, depth))
    }

    fn pop_mark(&mut self) -> Parse<(Vec<Value>, usize)> {
        let mark = self.marks.pop().ok_or("missing pickle mark")?;
        if mark > self.stack.len() {
            return Err("invalid pickle stack".into());
        }
        let items = self.stack.split_off(mark);
        let depth = items.iter().map(|(_, d)| *d).max().unwrap_or(0);
        Ok((items.into_iter().map(|(v, _)| v).collect(), depth))
    }

    /// Record that the container on top of the stack now holds deeper values.
    fn top(&mut self, depth: usize) -> Parse<Value> {
        if depth >= MAX_DEPTH {
            return Err("pickle is nested too deeply".into());
        }
        let top = self.stack.last_mut().ok_or("invalid pickle stack")?;
        top.1 = top.1.max(depth + 1);
        Ok(top.0.clone())
    }

    fn append(&mut self, items: Vec<Value>, depth: usize) -> Parse<()> {
        match self.top(depth)? {
            Value::List(list) => {
                list.borrow_mut().extend(items);
                Ok(())
            }
            _ => Err("pickle appends to something that is not a list".into()),
        }
    }

    fn set_items(&mut self, items: Vec<Value>, depth: usize) -> Parse<()> {
        let pairs = into_pairs(items)?;
        match self.top(depth)? {
            Value::Dict(dict) => {
                dict.borrow_mut().extend(pairs);
                Ok(())
            }
            _ => Err("pickle sets items on something that is not a dict".into()),
        }
    }

    fn memoize(&mut self, key: u32) -> Parse<()> {
        let top = self.stack.last().ok_or("invalid pickle stack")?.clone();
        self.memo.insert(key, top);
        Ok(())
    }

    fn recall(&mut self, key: u32) -> Parse<()> {
        let slot = self.memo.get(&key).ok_or("missing pickle memo entry")?;
        self.stack.push(slot.clone());
        Ok(())
    }

    fn reduce(&mut self) -> Parse<()> {
        let (mut parts, depth) = self.pop_n(2)?;
        let (Some(Value::Tuple(args)), Some(Value::Global(callable))) = (parts.pop(), parts.pop())
        else {
            return Err("unsupported pickle call".into());
        };
        // Protocol 2 stores bytes as `_codecs.encode(text, "latin1")`.
        if &*callable == "_codecs.encode" {
            let Some(Value::Str(text)) = args.first() else {
                return Err("unsupported pickle bytes".into());
            };
            let raw = text
                .chars()
                .map(|c| u8::try_from(u32::from(c)))
                .collect::<std::result::Result<Vec<u8>, _>>()
                .map_err(|_| "invalid latin1 text in pickle")?;
            self.push(Value::Bytes(raw.into()));
            return Ok(());
        }
        let object = Object {
            callable,
            args,
            state: RefCell::new(None),
        };
        self.push_nested(Value::Object(Rc::new(object)), depth)
    }

    fn run(mut self) -> Parse<Value> {
        loop {
            match self.byte()? {
                0x80 => {
                    self.byte()?;
                }
                0x95 => {
                    self.take(8)?;
                }
                b'.' => return self.pop().map(|(value, _)| value),
                b'(' => self.marks.push(self.stack.len()),
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let top = self.stack.last().ok_or("invalid pickle stack")?.clone();
                    self.stack.push(top);
                }
                b'N' => self.push(Value::None),
                0x88 => self.push(Value::Bool(true)),
                0x89 => self.push(Value::Bool(false)),
                b'J' => {
                    let v = i32::from_le_bytes(self.array()?);
                    self.push(Value::Int(v.into()));
                }
                b'K' => {
                    let v = self.byte()?;
                    self.push(Value::Int(v.into()));
                }
                b'M' => {
                    let v = u16::from_le_bytes(self.array()?);
                    self.push(Value::Int(v.into()));
                }
                0x8a => {
                    let len = usize::from(self.byte()?);
                    let raw = self.take(len)?;
                    if len > 8 {
                        return Err("pickle integer is too large".into());
                    }
                    let fill = if raw.last().is_some_and(|b| b & 0x80 != 0) {
                        0xff
                    } else {
                        0
                    };
                    let mut item = [fill; 8];
                    item[..len].copy_from_slice(raw);
                    self.push(Value::Int(i64::from_le_bytes(item)));
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.array()?);
                    self.push(Value::Float(v));
                }
                0x8c | b'U' => {
                    let len = usize::from(self.byte()?);
                    let v = self.text(len)?;
                    self.push(v);
                }
                b'X' | b'T' => {
                    let len = self.len_u32()?;
                    let v = self.text(len)?;
                    self.push(v);
                }
                0x8d => {
                    let len = self.len_u64()?;
                    let v = self.text(len)?;
                    self.push(v);
                }
                b'C' => {
                    let len = usize::from(self.byte()?);
                    let v = self.bytes(len)?;
                    self.push(v);
                }
                b'B' => {
                    let len = self.len_u32()?;
                    let v = self.bytes(len)?;
                    self.push(v);
                }
                0x8e | 0x96 => {
                    let len = self.len_u64()?;
                    let v = self.bytes(len)?;
                    self.push(v);
                }
                b')' => self.push(Value::Tuple(Rc::new(Vec::new()))),
                op @ 0x85..=0x87 => {
                    let (items, depth) = self.pop_n(usize::from(op - 0x84))?;
                    self.push_nested(Value::Tuple(Rc::new(items)), depth)?;
                }
                b't' => {
                    let (items, depth) = self.pop_mark()?;
                    self.push_nested(Value::Tuple(Rc::new(items)), depth)?;
                }
                b']' => self.push(Value::List(Rc::default())),
                b'l' => {
                    let (items, depth) = self.pop_mark()?;
                    self.push_nested(Value::List(Rc::new(RefCell::new(items))), depth)?;
                }
                b'a' => {
                    let (items, depth) = self.pop_n(1)?;
                    self.append(items, depth)?;
                }
                b'e' => {
                    let (items, depth) = self.pop_mark()?;
                    self.append(items, depth)?;
                }
                b'}' => self.push(Value::Dict(Rc::default())),
                b'd' => {
                    let (items, depth) = self.pop_mark()?;
                    let pairs = into_pairs(items)?;
                    self.push_nested(Value::Dict(Rc::new(RefCell::new(pairs))), depth)?;
                }
                b's' => {
                    let (items, depth) = self.pop_n(2)?;
                    self.set_items(items, depth)?;
                }
                b'u' => {
                    let (items, depth) = self.pop_mark()?;
                    self.set_items(items, depth)?;
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.push(Value::Global(format!("{module}.{name}").into()));
                }
                0x93 => {
                    let (parts, _) = self.pop_n(2)?;
                    let [Value::Str(module), Value::Str(name)] = parts.as_slice() else {
                        return Err("invalid pickle global".into());
                    };
                    let global = format!("{module}.{name}").into();
                    self.push(Value::Global(global));
                }
                b'R' | 0x81 => self.reduce()?,
                b'b' => {
                    let (state, depth) = self.pop()?;
                    // States of unknown objects are kept but never interpreted.
                    match self.top(depth)? {
                        Value::Object(object) => *object.state.borrow_mut() = Some(state),
                        _ => return Err("unsupported pickle state".into()),
                    }
                }
                b'q' => {
                    let key = self.byte()?;
                    self.memoize(key.into())?;
                }
                b'r' => {
                    let key = u32::from_le_bytes(self.array()?);
                    self.memoize(key)?;
                }
                0x94 => {
                    let key = u32::try_from(self.memo.len()).map_err(|_| "pickle too large")?;
                    self.memoize(key)?;
                }
                b'h' => {
                    let key = self.byte()?;
                    self.recall(key.into())?;
                }
                b'j' => {
                    let key = u32::from_le_bytes(self.array()?);
                    self.recall(key)?;
                }
                op => return Err(format!("unsupported pickle opcode 0x{op:02x}")),
            }
        }
    }
}

fn into_pairs(items: Vec<Value>) -> Parse<Vec<(Value, Value)>> {
    if items.len() % 2 != 0 {
        return Err("pickle dict has a key without a value".into());
    }
    let mut out = Vec::with_capacity(items.len() / 2);
    let mut items = items.into_iter();
    while let (Some(key), Some(value)) = (items.next(), items.next()) {
        out.push((key, value));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/pickle")
            .join(name);
        read_object_npy(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn reads_numpy_saved_masks_in_both_orders() {
        let seg = fixture("seg.npy");
        for key in ["masks", "masks_f", "masks_be"] {
            let array = seg.get(key).unwrap().to_array().unwrap().unwrap();
            assert_eq!(array.shape, [300, 2], "{key}");
            let want: Vec<f64> = (0..600).map(f64::from).collect();
            assert_eq!(array.to_f64().unwrap(), want, "{key}");
        }
    }

    #[test]
    fn reads_file_lists_with_memoized_objects() {
        let list = fixture("file_list.npy");
        let want = ["/data/x/a.tif", "/data/x/b.tif", "/data/x/c.tif"].map(PathBuf::from);
        for key in ["paths", "strings", "array", "objects"] {
            assert_eq!(
                list.get(key).unwrap().to_path_list().unwrap(),
                want,
                "{key}"
            );
        }
        for key in ["probs_a", "probs_b", "probs_scalars", "probs_list"] {
            assert_eq!(
                list.get(key).unwrap().to_f64_list().unwrap(),
                [0.25, 0.5, 0.25],
                "{key}"
            );
        }
        assert_eq!(list.get("flag").unwrap().as_bool(), Some(true));
        assert!(list.get("missing").is_none());
        assert!(list.get("none").unwrap().is_none());
    }

    #[test]
    fn damaged_pickles_are_errors() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pickle/seg.npy");
        let bytes = std::fs::read(path).unwrap();
        for len in 0..bytes.len() {
            assert!(read_object_npy(&bytes[..len]).is_err());
        }
        // Flipping bytes must never panic.
        for pos in 0..bytes.len().min(1200) {
            for flip in [0x01, 0x80, 0xff] {
                let mut bad = bytes.clone();
                bad[pos] ^= flip;
                if let Ok(value) = read_object_npy(&bad) {
                    if let Some(Ok(array)) = value.get("masks").and_then(|v| v.to_array()) {
                        let _ = array.to_f64();
                    }
                }
            }
        }
        let mut deep = vec![b')'];
        deep.extend(std::iter::repeat(0x85).take(1_000_000));
        deep.push(b'.');
        assert!(Reader::new(&deep).run().is_err());
    }
}
